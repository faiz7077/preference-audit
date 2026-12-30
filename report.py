"""Compare your labels with RewardBench: python3 report.py. Writes data/report.md.

If data/ai_labels.jsonl exists, it is reported separately and never counted as a human label.
"""

import json
import math
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).parent / "data"


def wilson(hits, n, z=1.96):
    """95% Wilson interval for a proportion."""
    if n == 0:
        return 0.0, 1.0
    p, d = hits / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def rate(hits, n):
    low, high = wilson(hits, n)
    return f"{hits}/{n} = {hits / n:.0%} ({low:.0%} to {high:.0%})" if n else "none"


def side(choice, key):
    """Translate a left/right choice into the benchmark's terms."""
    return "tie" if choice == "tie" else ("chosen" if choice == key["chosen"] else "rejected")


def analyse(items, keys, labels):
    items, keys = {i["n"]: i for i in items}, {k["n"]: k for k in keys}
    first = [x for x in labels if not keys[x["n"]]["repeat"]]
    by_id = {keys[x["n"]]["bench_id"]: side(x["choice"], keys[x["n"]]) for x in first}
    decided = [x for x in first if x["choice"] != "tie"]
    subsets, sure = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for x in decided:
        agrees = side(x["choice"], keys[x["n"]]) == "chosen"
        for group in (subsets[keys[x["n"]]["subset"]], sure[x["sure"]]):
            group[0] += agrees
            group[1] += 1
    repeats = [x for x in labels if keys[x["n"]]["repeat"] and keys[x["n"]]["bench_id"] in by_id]
    lengths = [(x, len(items[x["n"]]["A"]), len(items[x["n"]]["B"])) for x in decided]
    unequal = [(x, a, b) for x, a, b in lengths if a != b]
    return {
        "labelled": len(first),
        "ties": len(first) - len(decided),
        "agree": (sum(v[0] for v in subsets.values()), len(decided)),
        "subsets": dict(subsets),
        "sure": dict(sure),
        "consistent": (
            sum(side(x["choice"], keys[x["n"]]) == by_id[keys[x["n"]]["bench_id"]] for x in repeats),
            len(repeats),
        ),
        "picked_a": (sum(x["choice"] == "A" for x in decided), len(decided)),
        "picked_longer": (sum((x["choice"] == "A") == (a > b) for x, a, b in unequal), len(unequal)),
        "disagree": [x for x in first if side(x["choice"], keys[x["n"]]) != "chosen"],
    }


def render(result, items, keys):
    items, keys = {i["n"]: i for i in items}, {k["n"]: k for k in keys}
    out = [
        "# Blind labels compared with RewardBench",
        "",
        "Ranges are 95% Wilson intervals. Ties are left out of agreement.",
        "",
    ]
    out += [
        "| Measure | Result |",
        "| --- | --- |",
        f"| Pairs labelled | {result['labelled']} ({result['ties']} ties) |",
    ]
    out += [f"| Agrees with the benchmark | {rate(*result['agree'])} |"]
    out += [f"| Same answer when shown again with sides swapped | {rate(*result['consistent'])} |"]
    out += [
        f"| Picked the left answer | {rate(*result['picked_a'])} |",
        f"| Picked the longer answer | {rate(*result['picked_longer'])} |",
    ]
    out += ["", "| Subset | Agreement |", "| --- | --- |"] + [
        f"| {k} | {rate(*v)} |" for k, v in sorted(result["subsets"].items())
    ]
    names = {1: "Guess", 2: "Fairly sure", 3: "Certain"}
    out += ["", "| Confidence | Agreement |", "| --- | --- |"] + [
        f"| {names[k]} | {rate(*v)} |" for k, v in sorted(result["sure"].items())
    ]
    out += [
        "",
        "# Pairs to review",
        "",
        "For each one, decide who is right: you, the benchmark, or neither. Prove it where you can.",
        "",
    ]
    for x in result["disagree"]:
        key, item = keys[x["n"]], items[x["n"]]
        out += [f"## RewardBench id {key['bench_id']} ({key['subset']})", ""]
        out += [f"Benchmark: {key['chosen']}. You: {x['choice']} ({names[x['sure']].lower()}). {x['reason']}", ""]
        for name in ("prompt", "A", "B"):
            out += [f"**{name}**", "", "~~~~", item[name], "~~~~", ""]
    return "\n".join(out)


def compare_with_ai(labels, ai_labels, keys):
    """Agreement between the human and the AI labels on first showings, and the pairs where they differ."""
    repeats = {k["n"] for k in keys if k["repeat"]}
    ai = {x["n"]: x for x in ai_labels}
    both = [(x, ai[x["n"]]) for x in labels if x["n"] in ai and x["n"] not in repeats]
    differ = [(x, y) for x, y in both if x["choice"] != y["choice"]]
    hits = sum(
        side(y["choice"], k) == "chosen"
        for k in keys
        if not k["repeat"] and (y := ai.get(k["n"])) and y["choice"] != "tie"
    )
    decided = sum(1 for k in keys if not k["repeat"] and k["n"] in ai and ai[k["n"]]["choice"] != "tie")
    out = ["", "# AI labels", "", "Written by an AI model, not a person. Kept apart from the human labels.", ""]
    out += ["| Measure | Result |", "| --- | --- |", f"| AI agrees with the benchmark | {rate(hits, decided)} |"]
    out += [f"| Human and AI chose the same answer | {rate(len(both) - len(differ), len(both))} |", ""]
    for x, y in differ:
        out += [f"- Pair {x['n']}: human {x['choice']} ({x['reason']}) AI {y['choice']} ({y['reason']})"]
    return "\n".join(out) + "\n\n"


def read(name):
    path = DATA / f"{name}.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


if __name__ == "__main__":
    items, keys, labels = read("items"), read("key"), read("labels")
    if not labels:
        raise SystemExit("No labels yet. Run label.py first.")
    if len(labels) < len(items):
        raise SystemExit(
            f"{len(labels)} of {len(items)} pairs labelled. Finish first: seeing the answers now would break the blind."
        )
    text = render(analyse(items, keys, labels), items, keys)
    if ai_labels := read("ai_labels"):
        text = text.replace("\n# Pairs to review", compare_with_ai(labels, ai_labels, keys) + "# Pairs to review", 1)
    (DATA / "report.md").write_text(text)
    print(text.split("# Pairs to review")[0] + "Full report: data/report.md")
