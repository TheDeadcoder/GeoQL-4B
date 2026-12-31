"""Do the trainer and vLLM run the same model? In RL both use 16-bit numbers, and rounding alone puts a gap between
them. This compares them in 32 bits, where only a real difference is left.

  python rl/check_exact.py --base lfm3-1.7b --weights work/lfm3-1.7b/start --prompts out/dev-prompts.jsonl \
      --adapter out/lfm3-1.7b/start-rl/checkpoint-10 --out out/lfm3-1.7b/start-exact.json

vLLM answers the first 64 prompts at temperature 1 and the trainer's library scores the same tokens. With --adapter
both apply it next to the weights, as in RL. The check fails if the two log-probabilities differ by more than 0.001
per token on average. "signed" keeps the sign of the differences: rounding goes both ways and leaves it near zero.
"""

import argparse
import json
import os
import statistics
import sys
from pathlib import Path

import models

LIMIT, ANSWERS = 0.001, 64


def options(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", choices=models.BASES, required=True)
    ap.add_argument("--weights", help="folder of the model (default: the published base model)")
    ap.add_argument("--adapter")
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--out", required=True)
    return ap.parse_args(argv)


def answers(weights, adapter, prompts, end):
    """vLLM's answers, each with the log-probabilities of its tokens."""
    from vllm import LLM, SamplingParams

    request, serve = models.serving(adapter)
    llm = LLM(model=str(weights), dtype="float32", max_model_len=4096, **serve)
    params = SamplingParams(temperature=1.0, max_tokens=models.ANSWER_TOKENS, stop_token_ids=[end], logprobs=0)
    found = []
    for output in llm.generate([{"prompt_token_ids": ids} for ids in prompts], params, lora_request=request):
        sample = output.outputs[0]
        found.append((list(sample.token_ids), [at[i].logprob for i, at in zip(sample.token_ids, sample.logprobs)]))
    llm.llm_engine.engine_core.shutdown()  # the next model needs its memory
    return found


def main(argv=None):
    import torch
    from transformers import AutoModelForCausalLM

    opts = options(argv)
    tokenizer, weights = models.load_tokenizer(opts.base), opts.weights or models.fetch(opts.base)
    prompts = [models.prompt_ids(tokenizer, json.loads(line)["messages"]) for line in open(opts.prompts)][:ANSWERS]
    found = answers(weights, opts.adapter, prompts, tokenizer.eos_token_id)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(weights, dtype=torch.float32)
    if opts.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, opts.adapter)
    model.to(device).eval()
    gaps = []
    for prompt, (answer, theirs) in zip(prompts, found, strict=True):
        ids = torch.tensor([prompt + answer], device=device)
        with torch.no_grad():
            logits = model(ids, logits_to_keep=len(answer) + 1).logits[0, :-1]
        ours = logits.log_softmax(-1)[range(len(answer)), answer].tolist()
        gaps += [a - b for a, b in zip(ours, theirs, strict=True)]
    size = list(map(abs, gaps))
    report = {"answers": len(found), "tokens": len(gaps), "gap": statistics.mean(size), "largest": max(size),
              "signed": statistics.mean(gaps)}
    report["ok"] = report["gap"] <= LIMIT
    Path(opts.out).parent.mkdir(parents=True, exist_ok=True)
    Path(opts.out).write_text(json.dumps(report, indent=1))
    print(json.dumps(report))
    return report


if __name__ == "__main__":
    ok = main()["ok"]
    sys.stdout.flush()
    os._exit(0 if ok else 1)  # see answers.py
