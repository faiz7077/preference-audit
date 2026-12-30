"""RLHF in one small file, with no libraries: python3 toy_rlhf.py

The "language model" is only a table of probabilities over four possible answers to "What is 2 + 2?".
Everything else follows the real recipe: collect preferences, fit a reward model, then train the model on it.
"""

import math
import random

# Each answer is described by two numbers: is it correct, and how long is it (0 to 1).
ANSWERS = {
    "4": (1, 0.1),
    "4, because 2 + 2 = 4": (1, 0.4),
    "Great question! After careful thought it is 5": (0, 1.0),
    "5": (0, 0.1),
}
NAMES = list(ANSWERS)
START = [0.25, 0.25, 0.25, 0.25]


def careful(name):
    """This labeller mostly cares about being correct."""
    correct, length = ANSWERS[name]
    return 3 * correct + 0.5 * length


def lazy(name):
    """This labeller does not check the answer and is impressed by length."""
    correct, length = ANSWERS[name]
    return 0.5 * correct + 4 * length


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


def softmax(logits):
    top = max(logits)
    weights = [math.exp(x - top) for x in logits]
    return [w / sum(weights) for w in weights]


def collect(labeller, count, rng):
    """Step 1: show two answers, record which one the labeller prefers. People are not perfectly consistent."""
    pairs = []
    for _ in range(count):
        a, b = rng.sample(NAMES, 2)
        prefers_a = rng.random() < sigmoid(labeller(a) - labeller(b))
        pairs.append((a, b) if prefers_a else (b, a))
    return pairs


def fit_reward(pairs, steps=300, rate=0.5):
    """Step 2: find weights that give the chosen answer a higher score than the rejected one."""
    weights = [0.0, 0.0]
    for _ in range(steps):
        gradient = [0.0, 0.0]
        for chosen, rejected in pairs:
            gap = [c - r for c, r in zip(ANSWERS[chosen], ANSWERS[rejected])]
            surprise = 1 - sigmoid(sum(w * g for w, g in zip(weights, gap)))
            gradient = [total + surprise * g for total, g in zip(gradient, gap)]
        weights = [w + rate * g / len(pairs) for w, g in zip(weights, gradient)]
    return weights


def train_policy(weights, beta=0.5, steps=500, rate=0.5):
    """Step 3: raise the probability of high-reward answers. beta punishes moving far from the starting model."""
    rewards = [sum(w * f for w, f in zip(weights, ANSWERS[n])) for n in NAMES]
    logits = [math.log(p) for p in START]
    for _ in range(steps):
        probs = softmax(logits)
        value = [r - beta * math.log(p / s) for r, p, s in zip(rewards, probs, START)]
        average = sum(p * v for p, v in zip(probs, value))
        logits = [x + rate * p * (v - average) for x, p, v in zip(logits, probs, value)]
    return softmax(logits)


def train_dpo(pairs, beta=0.5, steps=500, rate=0.5):
    """The shortcut: skip the reward model and train on the pairs directly."""
    start = [math.log(p) for p in START]
    logits = start[:]
    for _ in range(steps):
        gradient = [0.0] * len(NAMES)
        for chosen, rejected in pairs:
            c, r = NAMES.index(chosen), NAMES.index(rejected)
            margin = beta * ((logits[c] - logits[r]) - (start[c] - start[r]))
            push = beta * (1 - sigmoid(margin))
            gradient[c] += push
            gradient[r] -= push
        logits = [x + rate * g / len(pairs) for x, g in zip(logits, gradient)]
    return softmax(logits)


def show(title, probs):
    print(f"\n{title}")
    for name, p in sorted(zip(NAMES, probs), key=lambda x: -x[1]):
        print(f"  {p:4.0%}  {name}")


if __name__ == "__main__":
    show("Before training", START)
    for title, labeller in (("careful labellers", careful), ("lazy labellers", lazy)):
        pairs = collect(labeller, 500, random.Random(0))
        weights = fit_reward(pairs)
        print(f"\n=== {title}\nReward model learned: correct = {weights[0]:+.1f}, length = {weights[1]:+.1f}")
        show("After RLHF", train_policy(weights))
        show("After DPO", train_dpo(pairs))
