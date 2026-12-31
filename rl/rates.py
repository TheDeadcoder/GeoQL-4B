"""Choose the learning rates of a model's main runs from its short runs, by the rule that was set before them.

  python rl/rates.py out/qwen3-4b --seed 0

E and R share one rate. It is 2e-5 if after 600 steps their mean greedy accuracy on the generated dev tasks is more than
2 points above the one at 5e-6, neither run is below the starting model or more than 3 points below its own best score,
and in the last 50 steps of each run fewer than 80% of the prompts have no paid answer. Otherwise it is 5e-6. G gets
1e-4 if that is more than 2 points above 2e-5 and not below the starting model, otherwise 2e-5. The choice and the
numbers behind it are written to rates.json.
"""

import argparse
import json
from pathlib import Path
from statistics import fmean

import grpo

SCORED = (150, 300, 450, 600)


def accuracy(stem):
    """Greedy accuracy on the generated dev tasks of all regions, without the benchmark's."""
    summary = json.loads(Path(f"{stem}-greedy-summary.json").read_text())
    parts = [p for name, p in summary.items() if isinstance(p, dict) and not name.startswith("benchmark")]
    return round(sum(p["pass"] * p["tasks"] for p in parts) / sum(p["tasks"] for p in parts), 2)


def unpaid(run, steps=50):
    """Percentage of the prompts of the last steps that have no paid answer."""
    paid = [row["paid"] for row in grpo.read(run, "rollouts.jsonl")][-steps * grpo.PROMPTS * grpo.SAMPLES:]
    prompts = [paid[i:i + grpo.SAMPLES] for i in range(0, len(paid), grpo.SAMPLES)]
    return round(100 * sum(not any(answers) for answers in prompts) / len(prompts), 2)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path, help="the model's folder in out/")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bits", type=int, choices=(16, 32), default=16)
    opts = ap.parse_args(argv)
    run = lambda *parts: opts.folder / ("-".join(map(str, parts)) + ("" if opts.bits == 16 else "-32bit"))
    start = accuracy(opts.folder / "start")
    curves = {rate: {arm: [accuracy(run(arm, opts.seed, rate, 600) / f"dev-{step}") for step in SCORED] for arm in "ER"}
              for rate in ("5e-6", "2e-5")}
    supervised = {rate: accuracy(run("G", opts.seed, rate, 2) / "dev-2") for rate in ("2e-5", "1e-4")}
    slow, fast = (fmean(curve[-1] for curve in curves[rate].values()) for rate in ("5e-6", "2e-5"))
    silent = {arm: unpaid(run(arm, opts.seed, "2e-5", 600)) for arm in "ER"}
    fulfilled = {
        "more than 2 points above 5e-6": fast - slow > 2,
        "not below the start": all(curve[-1] >= start for curve in curves["2e-5"].values()),
        "at most 3 points below its best": all(curve[-1] >= max(curve) - 3 for curve in curves["2e-5"].values()),
        "under 80% of the prompts unpaid": max(silent.values()) < 80}
    report = {
        "E and R": "2e-5" if all(fulfilled.values()) else "5e-6",
        "G": "1e-4" if supervised["1e-4"] - supervised["2e-5"] > 2 and supervised["1e-4"] >= start else "2e-5",
        "2e-5 for E and R is": fulfilled, "start": start, "accuracy": curves, "unpaid at 2e-5": silent,
        "accuracy of G": supervised}
    (opts.folder / "rates.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    main()
