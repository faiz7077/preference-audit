"""Build a blind labelling set from RewardBench.

Needs `pip install datasets`. Writes data/items.jsonl (what the labeller sees) and data/key.jsonl (the benchmark's
choice), so the labelling page never loads the answers.
"""

import argparse
import json
import random
from pathlib import Path

PLAN = {"hep-python": 8, "llmbar-natural": 4, "llmbar-adver-manual": 4}
REPEATS = 4  # shown a second time with the sides swapped, to measure how consistent the labeller is


def build(rows, plan=PLAN, repeats=REPEATS, seed=7, used=()):
    """used is the key of an earlier set: its pairs are left out and numbering continues, so labels cannot mix."""
    rng = random.Random(seed)
    seen = {k["bench_id"] for k in used}
    rows = [r for r in rows if r["id"] not in seen]
    picked = []
    for subset, count in plan.items():
        picked += rng.sample([r for r in rows if r["subset"] == subset], count)
    rng.shuffle(picked)

    def item(row, chosen_side, repeat):
        other = "B" if chosen_side == "A" else "A"
        shown = {chosen_side: row["chosen"], other: row["rejected"]}
        key = {"bench_id": row["id"], "subset": row["subset"], "chosen": chosen_side, "repeat": repeat}
        return {"prompt": row["prompt"], "A": shown["A"], "B": shown["B"]}, key

    pairs = [item(row, rng.choice("AB"), False) for row in picked]
    # Repeat the earliest items at the end, so the first answer is no longer fresh in memory.
    for row, (_, key) in list(zip(picked, pairs))[:repeats]:
        pairs.append(item(row, "B" if key["chosen"] == "A" else "A", True))
    items = [{"n": n, **shown} for n, (shown, _) in enumerate(pairs, len(used))]
    keys = [{"n": n, **key} for n, (_, key) in enumerate(pairs, len(used))]
    return items, keys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data"))
    parser.add_argument("--exclude", type=Path, help="key.jsonl of an earlier set whose pairs must not appear again")
    args = parser.parse_args()
    if (args.out / "labels.jsonl").exists():
        raise SystemExit("data/labels.jsonl exists. Move it away first, or the labels will not match the new sample.")

    from datasets import load_dataset

    used = [json.loads(line) for line in args.exclude.read_text().splitlines()] if args.exclude else []
    items, keys = build(list(load_dataset("allenai/reward-bench", split="filtered")), used=used)
    args.out.mkdir(exist_ok=True)
    for name, rows in (("items", items), ("key", keys)):
        (args.out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print(f"{len(items)} items written to {args.out}/")


if __name__ == "__main__":
    main()
