import json
import random
import sys
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
import audit_length  # noqa: E402
import label  # noqa: E402
import report  # noqa: E402
import sample  # noqa: E402
import toy_rlhf  # noqa: E402

ROWS = [
    {"id": i, "subset": s, "prompt": f"q{i}", "chosen": f"good{i}", "rejected": f"bad answer{i}"}
    for i, s in enumerate(["x"] * 10 + ["y"] * 10)
]
ITEMS, KEYS = sample.build(ROWS, {"x": 4, "y": 4}, repeats=3)


def answers(pick):
    return [{"n": k["n"], "choice": pick(k), "sure": 3, "reason": "r"} for k in KEYS]


def test_sample_hides_the_answer_and_matches_the_key():
    assert len(ITEMS) == 11 and set(ITEMS[0]) == {"n", "prompt", "A", "B"}
    for item, key in zip(ITEMS, KEYS):
        assert item[key["chosen"]].startswith("good")


def test_repeats_swap_sides():
    first = {k["bench_id"]: k["chosen"] for k in KEYS if not k["repeat"]}
    repeats = [k for k in KEYS if k["repeat"]]
    assert len(repeats) == 3 and all(k["chosen"] != first[k["bench_id"]] for k in repeats)


def test_second_set_shares_no_pairs_or_numbers_with_the_first():
    items, keys = sample.build(ROWS, {"x": 4, "y": 4}, repeats=3, used=KEYS)
    assert not {k["bench_id"] for k in keys} & {k["bench_id"] for k in KEYS}
    assert not {i["n"] for i in items} & {i["n"] for i in ITEMS} and [i["n"] for i in items] == [k["n"] for k in keys]


def test_report_for_a_labeller_who_always_agrees():
    result = report.analyse(ITEMS, KEYS, answers(lambda k: k["chosen"]))
    assert result["agree"] == (8, 8) and result["consistent"] == (3, 3)
    assert result["picked_longer"] == (0, 8) and result["disagree"] == []


def test_report_for_a_labeller_who_always_picks_left():
    result = report.analyse(ITEMS, KEYS, answers(lambda k: "A"))
    lefts = sum(k["chosen"] == "A" for k in KEYS if not k["repeat"])
    assert result["agree"] == (lefts, 8) and result["picked_a"] == (8, 8)
    assert result["consistent"] == (0, 3) and len(result["disagree"]) == 8 - lefts
    assert "RewardBench id" in report.render(result, ITEMS, KEYS)


def test_ties_are_left_out_of_agreement():
    result = report.analyse(ITEMS, KEYS, answers(lambda k: "tie"))
    assert result["ties"] == 8 and result["agree"] == (0, 0) and result["consistent"] == (3, 3)


def test_ai_labels_are_compared_but_kept_apart():
    ai = [{**x, "choice": "A"} for x in answers(lambda k: "A")]
    human = answers(lambda k: k["chosen"])
    lefts = sum(k["chosen"] == "A" for k in KEYS if not k["repeat"])
    text = report.compare_with_ai(human, ai, KEYS)
    assert f"AI agrees with the benchmark | {lefts}/8" in text and f"same answer | {lefts}/8" in text
    assert text.count("- Pair") == 8 - lefts and "not a person" in text


def test_wilson_matches_a_known_value():
    low, high = report.wilson(2, 10)
    assert (round(low, 3), round(high, 3)) == (0.057, 0.510)


@pytest.fixture
def server(tmp_path):
    (tmp_path / "items.jsonl").write_text("".join(json.dumps(i) + "\n" for i in ITEMS))
    httpd = HTTPServer(("127.0.0.1", 0), label.make_handler(tmp_path))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}", tmp_path
    httpd.shutdown()


def post(url, body, kind="application/json"):
    request = urllib.request.Request(url + "/label", json.dumps(body).encode(), {"Content-Type": kind})
    try:
        return urllib.request.urlopen(request).status
    except urllib.error.HTTPError as error:
        return error.code


def test_server_saves_each_label_once_and_moves_on(server):
    url, data = server
    good = {"n": 0, "choice": "A", "sure": 2, "reason": "because"}
    assert post(url, {**good, "reason": " "}) == 400 and post(url, {**good, "choice": "C"}) == 400
    assert post(url, good, "text/plain") == 404
    assert post(url, good) == 200 and post(url, good) == 400
    assert len((data / "labels.jsonl").read_text().splitlines()) == 1
    state = json.load(urllib.request.urlopen(url + "/next"))
    assert state["labelled"] == 1 and state["item"]["n"] == 1 and "chosen" not in state["item"]


def test_length_scores_count_ties_as_half():
    pairs = [("aa", "a"), ("a", "aa"), ("a", "b"), ("aaa", "a")]
    rows = [{"subset": "s", "chosen": c, "rejected": r} for c, r in pairs]
    assert audit_length.length_scores(rows) == {"s": (0.625, 4)}


def test_toy_rlhf_learns_what_the_labellers_reward():
    best = {}
    for labeller in (toy_rlhf.careful, toy_rlhf.lazy):
        weights = toy_rlhf.fit_reward(toy_rlhf.collect(labeller, 500, random.Random(0)))
        probs = toy_rlhf.train_policy(weights)
        best[labeller.__name__] = toy_rlhf.NAMES[probs.index(max(probs))]
    assert toy_rlhf.ANSWERS[best["careful"]][0] == 1 and toy_rlhf.ANSWERS[best["lazy"]][0] == 0
