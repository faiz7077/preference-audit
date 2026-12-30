"""How far does a rule that only looks at answer length get on RewardBench? python audit_length.py"""

from collections import defaultdict


def length_scores(rows):
    """Per subset: share of pairs where the preferred answer is the longer one. Equal lengths count as half."""
    totals = defaultdict(lambda: [0.0, 0])
    for row in rows:
        chosen, rejected = len(row["chosen"]), len(row["rejected"])
        totals[row["subset"]][0] += 0.5 if chosen == rejected else chosen > rejected
        totals[row["subset"]][1] += 1
    return {subset: (hits / n, n) for subset, (hits, n) in totals.items()}


if __name__ == "__main__":
    from datasets import load_dataset

    scores = length_scores(load_dataset("allenai/reward-bench", split="filtered"))
    print("| Subset | Pairs | Pick longer | Pick shorter |\n| --- | --- | --- | --- |")
    for subset, (longer, n) in sorted(scores.items(), key=lambda x: -abs(x[1][0] - 0.5)):
        print(f"| {subset} | {n} | {longer:.0%} | {1 - longer:.0%} |")
