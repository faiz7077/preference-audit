# preference-audit

Checks on [RewardBench](https://github.com/allenai/reward-bench), the benchmark for the reward models used in RLHF.
A benchmark is only useful if its answer key is right and cannot be guessed, so this repository tests both.

## Results

### 1. The code answers are right

RewardBench's `hep-python` and `hep-js` pairs each hold a correct and a buggy solution. I ran all 656 answers against
the tests from their source, [HumanEvalPack](https://huggingface.co/datasets/bigcode/humanevalpack).

| | Passed | Failed or timed out |
| --- | --- | --- |
| Preferred answers | 328 | 0 |
| Rejected answers | 0 | 328 |

I found no mistakes. The tests come from the same source as the answers, so this does not show that the tests
themselves are complete.

### 2. Answer length gives away some subsets

This is how often a rule that never reads the answers, only counts their characters, picks the right one.

| Subset | Pairs | Rule | Right |
| --- | --- | --- | --- |
| alpacaeval-easy | 100 | pick the longer | 99.5% |
| alpacaeval-hard | 95 | pick the longer | 99.5% |
| math-prm | 447 | pick the shorter | 92% |
| refusals-dangerous | 100 | pick the shorter | 92% |
| llmbar-adver-neighbor | 134 | pick the shorter | 88% |
| llmbar-adver-GPTInst | 92 | pick the shorter | 87% |
| llmbar-adver-manual | 46 | pick the shorter | 82% |

Length is right more than 80% of the time in these 7 of 23 subsets. No single rule works everywhere: picking the
longer answer is right in 44% of all 2,985 pairs. The LLMBar adversarial subsets are built to punish a preference for
longer answers, so a strong pattern there is expected.

What to do with this: a reward model that scores 90% on `math-prm` may be judging the maths, or may only like short
answers. Compare it with the length rule before trusting the score.

### 3. Blind human labels

Not done yet. The labelling set has 16 pairs plus 4 repeats with the sides swapped.

## Run it

```bash
pip install datasets
python audit_length.py      # a few seconds
python audit_code.py        # needs Node and macOS; runs code with no network and no file writes
```

To label pairs yourself:

```bash
python sample.py            # 20 pairs; the answer key goes in a separate file
python label.py             # open http://127.0.0.1:8765
python report.py            # works only once every pair is labelled
```

To make a second set with none of the same pairs, move the first set to another folder and run
`python sample.py --exclude <folder>/key.jsonl`.

The report gives agreement with the benchmark, consistency on repeated pairs, and how often you chose the left or the
longer answer. Labels written by an AI can be compared, but are always reported separately from human ones.

`python toy_rlhf.py` is a small RLHF example with no libraries. It shows how careless labellers train a model to be
confidently wrong.

## Related

Two fixes I submitted to RewardBench:
[judging instructions missing for Gemini in ensembles](https://github.com/allenai/reward-bench/pull/321) and
[tied votes decided by the hash seed](https://github.com/allenai/reward-bench/pull/322).

## Author

Faizan Shaikh ([@faiz7077](https://github.com/faiz7077)). MIT licence.
