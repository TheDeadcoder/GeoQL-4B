"""Score files of answers (answers.py) and write FILE-summary.json for each FILE.jsonl.

  python rl/score.py out/lfm3-1.7b/start-t1.jsonl --tasks geoql-env/data/rl-tasks/dev/tl-timor-leste benchmark:test
  python rl/score.py out/qwen3-4b/sft/checkpoint-*-greedy.jsonl --overpassnl --best out/qwen3-4b/sft/best.txt

With --tasks the environment grades every answer on the real world and on every witness world, and every task needs
the same number of answers. Each entry of --tasks gets its own part of the summary, and FILE-verdicts.jsonl gets one
line per answer. --keep writes the ids of the tasks to train on: some answer is right on the real world, and not every
answer is right on every world. The summary then has the shares of the tasks on which the answers to a task earn
different rewards under E ("signal_e"), under R ("signal_r"), and on which E and R pay some answer differently.
With --overpassnl the answers are to OverpassNL's dev questions and get the offline text score of score_offline.py;
--best writes the name of the file that scores highest, the first of equals.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import models


def text_score(rows):
    from reward import FENCE_RE, chrf_score, exact_match, extract_query, kvs_proxy, struct_proxy
    from score_offline import DATA, FALLBACK

    references = [line.strip() for line in open(Path(DATA) / "dataset.dev.query")]
    answers = {int(row["task"].rpartition("-")[2]): row["response"] for row in rows}
    if sorted(answers) != list(range(len(references))) or len(rows) != len(references):
        raise SystemExit(f"{len(rows)} answers to {len(references)} questions")
    totals = defaultdict(float)
    for i, reference in enumerate(references):
        query, error = extract_query(answers[i])
        if query is None and error in ("trailing_text", "multiple_blocks"):
            query = next((block.strip() for block in FENCE_RE.findall(answers[i])), None)
        query = " ".join(query.split()) if query else FALLBACK
        parts = {"chrf": chrf_score(query, reference), "kvs": kvs_proxy(query, reference),
                 "struct": struct_proxy(query, reference)}
        for name, value in {"text": sum(parts.values()) / 3, "exact": exact_match(query, reference), **parts}.items():
            totals[name] += value
    return {name: round(100 * value / len(references), 2) for name, value in totals.items()}


def share(rows, test):
    return round(100 * sum(map(test, rows)) / len(rows), 2)


def grade(rows, grader):
    counts = Counter(r["task"] for r in rows)
    if set(counts) != set(grader.tasks) or len(set(counts.values())) != 1:
        raise SystemExit(f"{len(rows)} answers to {len(counts)} tasks, not as many to each of the {len(grader.tasks)}")
    verdicts = grader.verdicts([r["task"] for r in rows], [r["response"] for r in rows])
    return [{"task": r["task"], "epoch": r["epoch"], **v} for r, v in zip(rows, verdicts, strict=True)]


def signals(records):
    by = defaultdict(list)
    for r in records:
        by[r["task"]].append((r["category"] == "pass", r["real"]))
    varies = lambda arm: share(by.values(), lambda pays: len({pay[arm] for pay in pays}) > 1)
    return {"signal_e": varies(0), "signal_r": varies(1),
            "e_and_r_differ": share(by.values(), lambda pays: any(e != r for e, r in pays))}


def options(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--tasks", nargs="+")
    source.add_argument("--overpassnl", action="store_true")
    ap.add_argument("--keep")
    ap.add_argument("--best")
    return ap.parse_args(argv)


def main(argv=None):
    opts = options(argv)
    if opts.tasks:
        from env_grade import Grader, keep
        grader = Grader(models.load_tasks(opts.tasks))
        groups = {Path(ref).name: {task.id for task in models.load_tasks([ref])} for ref in opts.tasks}
    best = (-1.0, "")
    for file in opts.files:
        rows, stem = [json.loads(line) for line in open(file)], file.removesuffix(".jsonl")
        summary = {"answers": len(rows), "opens": share(rows, lambda r: r["opens"]),
                   "cut": share(rows, lambda r: r["finish"] == "length")}
        if opts.tasks:
            records = grade(rows, grader)
            with open(f"{stem}-verdicts.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in records)
            for name, ids in groups.items():
                part = [r for r in records if r["task"] in ids]
                summary[name] = {"tasks": len(ids), "pass": share(part, lambda r: r["category"] == "pass"),
                                 "real": share(part, lambda r: r["real"])}
            if opts.keep:
                kept = keep(records)
                Path(opts.keep).write_text("".join(task + "\n" for task in kept))
                summary |= {"kept": len(kept), **signals(records)}
        else:
            summary |= text_score(rows)
            best = max(best, (summary["text"], Path(stem).name), key=lambda pair: pair[0])
        Path(f"{stem}-summary.json").write_text(json.dumps(summary, indent=1))
        print(json.dumps({"file": file, **summary}))
    if opts.best:
        Path(opts.best).write_text(best[1] + "\n")


if __name__ == "__main__":
    main()
