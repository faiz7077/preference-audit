"""Check RewardBench's code answers by running them: python audit_code.py. Needs `pip install datasets`, Node and macOS.

RewardBench's hep-python and hep-js pairs come from HumanEvalPack, which has tests. The preferred answer should pass
them and the rejected answer should fail. Code runs in the macOS sandbox with no network and no file writes.
"""

import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RULES = '(version 1)(allow default)(deny network*)(deny file-write*)(allow file-write* (literal "/dev/null"))'
# console.assert only prints by default, and one task needs the js-md5 package, which Node's crypto can replace.
JS_SETUP = """console.assert = (ok) => { if (!ok) throw new Error('assertion failed') };
const realRequire = require;
globalThis.require = (name) => name === 'js-md5'
  ? (text) => realRequire('crypto').createHash('md5').update(text).digest('hex') : realRequire(name);
"""


def reason(stderr):
    """The last error line, which says whether a test failed or the setup is broken."""
    lines = [x.strip() for x in stderr.splitlines() if re.match(r"\s*(\w|\.)*(Error|Exception)\b", x)]
    return lines[-1][:160] if lines else stderr.strip()[-160:]


def run(lang, code, limit=10):
    if lang == "js":
        command, code = ["node", "-"], JS_SETUP + code
    else:
        command = [sys.executable, "-I", "-B", "-"]
    try:
        done = subprocess.run(
            ["sandbox-exec", "-p", RULES, *command], input=code, capture_output=True, text=True, timeout=limit, cwd="/"
        )
    except subprocess.TimeoutExpired:
        return "timeout", ""
    return ("pass", "") if done.returncode == 0 else ("fail", reason(done.stderr))


def load_pairs():
    from datasets import load_dataset

    bench = list(load_dataset("allenai/reward-bench", split="filtered"))
    for lang in ("python", "js"):
        source = {}
        for x in load_dataset("bigcode/humanevalpack", lang, split="test"):
            source[x["canonical_solution"].strip(), x["buggy_solution"].strip()] = x
        for row in (r for r in bench if r["subset"] == f"hep-{lang}"):
            x = source[row["chosen"].strip(), row["rejected"].strip()]
            for answer in ("chosen", "rejected"):
                parts = [x["import"], x["test_setup"], x["declaration"] + row[answer], x["test"]]
                yield {"lang": lang, "id": row["id"], "answer": answer}, "\n".join(parts)


if __name__ == "__main__":
    jobs = list(load_pairs())
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda job: run(job[0]["lang"], job[1]), jobs))
    rows = [{**info, "result": result, "why": why} for (info, _), (result, why) in zip(jobs, results)]
    Path("data").mkdir(exist_ok=True)
    Path("data/code_audit.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    for key, count in sorted(Counter((r["lang"], r["answer"], r["result"]) for r in rows).items()):
        print(*key, count)
    odd = [r for r in rows if (r["answer"] == "chosen") != (r["result"] == "pass")]
    print(f"{len(odd)} answers disagree with the benchmark", *odd, sep="\n")
