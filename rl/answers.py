"""Write a model's answers to chat prompts with vLLM: one greedy answer, samples at temperature 1, or both.

  python rl/answers.py --base qwen3-4b --weights work/qwen3-4b/start --adapter out/qwen3-4b/E-1/checkpoint-600 \
      --prompts out/dev-prompts.jsonl --greedy --samples 8 --out out/qwen3-4b/E-1/dev-600

PROMPTS are JSON lines {"task", "messages"} (env_prompts.py). OUT-greedy.jsonl and OUT-t1.jsonl are predictions for
score.py and `geoql-env score`. vLLM applies the adapter next to the weights, as in RL; with --merge it is merged into a
temporary copy of them first, as in a starting model. "opens" tells whether the answer starts with the code block and
"finish" is "length" if it was cut off.
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import models
from merge import merge


def options(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=models.BASES, required=True)
    ap.add_argument("--weights", help="folder of the model (default: the published base model)")
    ap.add_argument("--adapter")
    ap.add_argument("--merge", action="store_true", help="merge the adapter into the weights")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--answer-tokens", type=int, default=models.ANSWER_TOKENS)
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args(argv)


def main(argv=None):
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    opts = options(argv)
    tokenizer = models.load_tokenizer(opts.base)
    rows = [json.loads(line) for line in open(opts.prompts)]
    prompts = [{"prompt_token_ids": models.prompt_ids(tokenizer, row["messages"])} for row in rows]
    modes = {"greedy": (1, 0.0)} if opts.greedy else {}
    if opts.samples:
        modes["t1"] = (opts.samples, 1.0)
    with tempfile.TemporaryDirectory() as folder:
        weights, adapter, serve = opts.weights or models.fetch(opts.base), None, {}
        if opts.merge:
            merge(weights, opts.adapter, folder)
            weights = folder
        elif opts.adapter:
            rank = json.loads((Path(opts.adapter) / "adapter_config.json").read_text())["r"]
            adapter, serve = LoRARequest("adapter", 1, opts.adapter), {"enable_lora": True, "max_lora_rank": rank}
        llm = LLM(model=str(weights), dtype="bfloat16", max_model_len=4096, **serve)
        for mode, (n, temperature) in modes.items():
            # vLLM gives sample k the seed `seed + k`; every prompt gets seeds of its own
            params = [SamplingParams(n=n, temperature=temperature, max_tokens=opts.answer_tokens,
                                     stop_token_ids=[tokenizer.eos_token_id], seed=opts.seed + i * n)
                      for i in range(len(rows))]
            with open(f"{opts.out}-{mode}.jsonl", "w") as f:
                for row, output in zip(rows, llm.generate(prompts, params, lora_request=adapter), strict=True):
                    for epoch, sample in enumerate(output.outputs, 1):
                        text = models.answer_text(tokenizer, sample.token_ids)
                        f.write(json.dumps({
                            "task": row["task"], "epoch": epoch, "model": opts.adapter or opts.weights or opts.base,
                            "mode": "single_shot", "response": text, "finish": sample.finish_reason,
                            "opens": text.startswith(models.FENCE)}, ensure_ascii=False) + "\n")
            print(f"{len(rows)} x {n} answers in {opts.out}-{mode}.jsonl")
    return llm


if __name__ == "__main__":
    # vLLM can crash while Python shuts down, which would fail a stage whose answers are all written
    main().llm_engine.engine_core.shutdown()
    sys.stdout.flush()
    os._exit(0)
