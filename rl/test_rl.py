"""Tests of the RL study's code on the CPU, with tiny random models of the three architectures and no vLLM.

  python rl/test_rl.py                      # all; needs geoql-env, its generated tasks and data_out/sft_train.jsonl
  python rl/test_rl.py Examples.test_lfm3   # one

The tokenizers and configurations of the real models are read from checkpoints/tokenizers/<model>. With
HF_HUB_OFFLINE=0 those that are missing are downloaded.
"""

import contextlib
import json
import os
import random
import re
import shutil
import sys
import tempfile
import unittest
import unittest.mock
import zlib
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import answers
import check_engine
import check_exact
import grpo
import job
import merge
import models
import rates
import score
import sft

ENV = Path(os.environ.get("GEOQL_ENV", models.ROOT.parent / "geoql-env"))
RL_TASKS = ENV / "data/rl-tasks"
TASKS = RL_TASKS / "train/li-liechtenstein"
SFT_DATA = models.ROOT / "data_out/sft_train.jsonl"
VERDICTS = [("pass", True), ("wrong_witness", True), ("wrong_real", False), ("rejected", False)]


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def tiny(name, folder):
    """A random model with the architecture and vocabulary of a real one, saved like the published weights."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM
    config = models.load(AutoConfig, name)
    kinds = sorted(set(getattr(config, "layer_types", None) or ["full_attention"]))
    config.layer_types = kinds if len(kinds) > 1 else kinds * 2
    config.num_hidden_layers = len(config.layer_types)
    config.hidden_size, config.intermediate_size, config.head_dim = 64, 128, 16
    config.num_attention_heads, config.num_key_value_heads = 4, 2
    torch.manual_seed(0)
    AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).save_pretrained(folder)
    return str(folder)


class Stub:
    """Verdicts drawn from the answer's text, and a crash at one call if asked for."""

    def __init__(self, crash_at=None):
        self.calls, self.crash_at = 0, crash_at

    def verdicts(self, task_ids, texts):
        self.calls += 1
        if self.calls == self.crash_at:
            raise RuntimeError("machine lost")
        drawn = (VERDICTS[zlib.crc32(text.encode()) % len(VERDICTS)] for text in texts)
        return [{"category": category, "real": real} for category, real in drawn]


def EndToken(trainer):
    """A random model never ends its answer by itself."""
    trainer.generation_config.forced_eos_token_id = trainer.processing_class.eos_token_id


class Engine:
    """Stands in for vLLM: random answers that end, with their log-probabilities under the weights and the adapter it
    finds on the disk."""

    def __init__(self, model, **kwargs):
        from transformers import AutoModelForCausalLM
        self.load, self.paths = lambda: AutoModelForCausalLM.from_pretrained(model, dtype="float32"), []
        self.settings, self.shift = kwargs, 0
        self.llm_engine = SimpleNamespace(engine_core=SimpleNamespace(shutdown=lambda: None))

    def adapted(self, request):
        from peft import PeftModel
        return PeftModel.from_pretrained(self.load(), request.path)

    def generate(self, prompts, sampling_params, use_tqdm=True, lora_request=None):
        import torch
        model, outputs = (self.adapted(lora_request) if lora_request else self.load()).eval(), []
        self.paths.append(lora_request and lora_request.path)
        for prompt in prompts:
            answer = random.choices(range(1000, 5000), k=sampling_params.max_tokens - 1)
            answer.append(sampling_params.stop_token_ids[0])
            with torch.no_grad():
                out = model(torch.tensor([prompt["prompt_token_ids"] + answer]), logits_to_keep=len(answer) + 1)
            found = out.logits[0, :-1].log_softmax(-1)[range(len(answer)), answer].tolist()
            outputs.append(SimpleNamespace(prompt_token_ids=prompt["prompt_token_ids"], outputs=[SimpleNamespace(
                token_ids=answer, logprobs=[
                    {i: SimpleNamespace(logprob=p + self.shift, rank=1)} for i, p in zip(answer, found)])]))
        return outputs


class Deaf(Engine):
    """Never applies an adapter."""

    def adapted(self, request):
        return self.load()


class Apart(Engine):
    """Reports other log-probabilities than the trainer's."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.shift = 0.05


def with_engine(engine):
    """Take the path of a GPU machine, but on the CPU and with `engine` for vLLM."""
    from trl import GRPOTrainer  # noqa: F401  before sys.modules is patched, or it would be imported twice
    from trl.generation import vllm_generation
    parts = {"LLM": engine, "SamplingParams": SimpleNamespace}
    request = lambda name, number, path: SimpleNamespace(name=name, number=number, path=path)
    stack, patch, precision = contextlib.ExitStack(), unittest.mock.patch, models.precision
    stack.enter_context(patch.dict(os.environ))
    stack.enter_context(patch.dict(sys.modules, {
        "vllm": SimpleNamespace(**parts), "vllm.lora.request": SimpleNamespace(LoRARequest=request)}))
    stack.enter_context(patch.multiple(vllm_generation, create=True, is_vllm_available=lambda **_: True, **parts))
    stack.enter_context(patch.object(models, "precision", lambda cpu, bits=16: precision(True)))
    return stack


class Folder(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name)


class Examples(unittest.TestCase):
    """A training example starts with the generation prompt's tokens and goes on as the template itself writes it."""

    def check(self, name):
        tokenizer, count = models.load_tokenizer(name), 0
        for row in rows(SFT_DATA):
            example, messages = models.example(tokenizer, row["messages"]), row["messages"]
            start = example["labels"].count(-100)
            whole = tokenizer.apply_chat_template(messages, tokenize=True, return_dict=True, **models.TEMPLATE)
            whole = whole["input_ids"]
            self.assertEqual(example["input_ids"][:start], models.prompt_ids(tokenizer, messages[:-1]))
            self.assertEqual(example["input_ids"], whole[:len(example["input_ids"])])
            self.assertEqual(tokenizer.decode(whole[len(example["input_ids"]):]).strip(), "")
            self.assertEqual(example["labels"][start:], example["input_ids"][start:])
            self.assertEqual(models.answer_text(tokenizer, example["labels"][start:]), messages[-1]["content"])
            count += 1
        self.assertEqual(count, 10_983)

    def test_qwen3(self):
        self.check("qwen3-4b")

    def test_lfm3(self):
        self.check("lfm3-1.7b")

    def test_granite(self):
        self.check("granite-4.2-3b")


class Positions(Folder):
    def test_only_lfm3_gets_a_clearer_configuration(self):
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM
        for name in models.BASES:
            published, folder = models.TOKENIZERS / name, self.folder / name
            settled = Path(models.settle_positions(published, folder))
            self.assertEqual(settled, folder if name == "lfm3-1.7b" else published)
        rope = lambda path: json.loads((path / "config.json").read_text()).pop("rope_parameters")
        old, new = rope(published.parent / "lfm3-1.7b"), rope(self.folder / "lfm3-1.7b")
        self.assertEqual(new.pop("full_attention"), {**old.pop("full_attention"), "rope_type": "proportional"})
        self.assertEqual(new, old)
        self.assertEqual({p.name for p in (self.folder / "lfm3-1.7b").iterdir()},
                         {p.name for p in (published.parent / "lfm3-1.7b").iterdir()})

        # half of each head must not move with the word position
        weights = tiny("lfm3-1.7b", self.folder / "weights")
        settled = models.settle_positions(weights, self.folder / "settled")
        turned = {}
        for path in (weights, settled):
            model = AutoModelForCausalLM.from_pretrained(path, config=AutoConfig.from_pretrained(path))
            _, sin = model.model.rotary_emb(torch.zeros(1), torch.arange(5)[None], "full_attention")
            turned[str(path)] = (sin[0, 4] != 0).float().mean().item()
        self.assertEqual(list(turned.values()), [1.0, 0.5])


class Rewards(unittest.TestCase):
    def test_gold_answers_fit_the_answer_cap_and_earn_every_reward(self):
        tasks = models.load_tasks(["benchmark", RL_TASKS])
        golds = [models.gold_answer(task) for task in tasks]
        for name in models.BASES:
            tokenizer = models.load_tokenizer(name)
            longest = max(map(len, tokenizer(golds, add_special_tokens=False)["input_ids"]))
            self.assertLess(longest, models.ANSWER_TOKENS)
        for task, gold in zip(tasks, golds):
            row = {"category": "pass", "real": True,
                   **grpo.similarity(gold, task.interpretations[0].program)}
            self.assertEqual([grpo.pay(arm, [row], 0, 1) for arm in "ERN"], [[1.0]] * 3)
            self.assertAlmostEqual(grpo.pay("S", [row], 0, 1)[0], 1.0, msg=task.id)

    def test_what_each_arm_pays(self):
        step = [{"category": category, "real": real, "format": -0.25, "kvs": 1, "struct": 0, "chrf": 0.5, "em": 0}
                for category, real in VERDICTS * 16]
        self.assertEqual(grpo.pay("E", step, 0, 1)[:4], [1, 0, 0, 0])
        self.assertEqual(grpo.pay("R", step, 0, 1)[:4], [1, 1, 0, 0])
        self.assertAlmostEqual(grpo.pay("S", step, 0, 1)[0], -0.25 + 0.45 + 0.5 * 0.2)
        shuffled = grpo.pay("N", step, 0, 1)
        self.assertEqual(sorted(shuffled), sorted(grpo.pay("E", step, 0, 1)))
        self.assertEqual(shuffled, grpo.pay("N", step, 0, 1))
        self.assertEqual(len({tuple(grpo.pay("N", step, seed, n)) for seed in (0, 1) for n in (1, 2)}), 4)

    def test_task_order(self):
        ids = [f"t{i}" for i in range(20)]
        order = grpo.task_order(ids, 1, 50)
        self.assertEqual(order, grpo.task_order(random.Random(5).sample(ids, 20), 1, 50))
        self.assertEqual(order[:30], grpo.task_order(ids, 1, 30))
        self.assertNotEqual(order, grpo.task_order(ids, 2, 50))
        self.assertEqual([sorted(order[i:i + 20]) for i in (0, 20)], [sorted(ids)] * 2)

    def test_shares_of_tasks_with_a_signal(self):
        right, unnoticed, wrong = VERDICTS[:3]  # right everywhere, only on the real map, and nowhere
        answers = {"solved": [right, right], "both": [right, wrong], "only R": [unnoticed, wrong],
                   "only R again": [wrong, unnoticed], "only E": [right, unnoticed], "fooled": [unnoticed, unnoticed],
                   "lost": [wrong, wrong]}
        records = [{"task": task, "category": category, "real": real}
                   for task, verdicts in answers.items() for category, real in verdicts]
        self.assertEqual(score.signals(records), {"signal_e": 28.57, "signal_r": 42.86, "e_and_r_differ": 57.14})


class Limits(Folder):
    """The rules that end a run and the one that picks the learning rates."""

    def stops(self, name, values, lost=None):
        """Whether a run stops whose steps log these values and good ones for everything else, except `lost`."""
        good = {"loss": 0.1, grpo.GAP: 0.01, "sampling/frac_modified_importance_sampling_ratio": 0.0,
                "sampling/importance_sampling_ratio/mean": 1.0}
        good.pop(lost, None)
        (self.folder / "stopped.txt").unlink(missing_ok=True)
        steps = [{"step": i, **good, name: value} for i, value in enumerate(values, 1)]
        (self.folder / "history.jsonl").write_text("".join(
            json.dumps(row) + "\n" for row in [*steps, {"step": len(steps), "train_loss": 0.1}]))
        try:
            grpo.check_engines(self.folder)
        except SystemExit as reason:
            self.assertIn(name, str(reason))
            self.assertIn(name, (self.folder / "stopped.txt").read_text())
            return True
        return (self.folder / "stopped.txt").exists()

    def test_engines_apart_for_25_steps(self):
        _, gap, left_out, weight = grpo.LIMITS
        self.assertFalse(self.stops(gap, [0.02] * 60))
        self.assertFalse(self.stops(gap, [0.09] * 24))
        self.assertFalse(self.stops(gap, [0.01] * 30 + [0.2] + [0.01] * 30))
        self.assertTrue(self.stops(gap, [0.01] * 300 + [0.03] * 25 + [0.01] * 300))
        self.assertFalse(self.stops(left_out, [1 / 64, 0, 0] * 20))
        self.assertTrue(self.stops(left_out, [1 / 64, 1 / 64, 0] * 20))
        self.assertFalse(self.stops(weight, [0.85, 1.15] * 20))
        self.assertTrue(self.stops(weight, [0.89] * 25))
        self.assertTrue(self.stops(weight, [1.11] * 25))
        self.assertTrue(self.stops("loss", [0.1] * 30 + [float("nan")]))
        with self.assertRaises(KeyError):  # a limit must not go quiet because TRL has renamed its value
            self.stops("loss", [0.1] * 25, lost=gap)

    def test_answers_without_a_result(self):
        self.assertEqual([grpo.no_result({"category": category, "real": real}) for category, real in (
            ("timeout", False), ("runtime_error", False), ("timeout", True), ("wrong_real", False))],
            [True, True, False, False])
        grpo.check_results(self.folder, 192, 38_400)
        with self.assertRaises(SystemExit):
            grpo.check_results(self.folder, 193, 38_400)

    def test_learning_rates(self):
        def summary(path, first, second):
            path.parent.mkdir(parents=True, exist_ok=True)
            Path(f"{path}-greedy-summary.json").write_text(json.dumps({
                "answers": 427, "dev-a": {"tasks": 180, "pass": first}, "dev-b": {"tasks": 180, "pass": second},
                "benchmark:test": {"tasks": 67, "pass": 99}}))

        def choice(slow=(50, 50), fast=(53, 53), before=(52, 52), unpaid=0.5, g=(40, 43)):
            summary(self.folder / "start", 30, 50)
            for rate, last in (("5e-6", slow), ("2e-5", fast)):
                for arm, value, best in zip("ER", last, before):
                    run = self.folder / f"{arm}-0-{rate}-600"
                    for step in rates.SCORED:
                        summary(run / f"dev-{step}", *[
                            value if step == 600 else best if step == 300 else min(best, 45)] * 2)
                    paid = [0.0] * 8000 + [float(i % 8 == 0 and i / 3200 >= unpaid) for i in range(3200)]
                    (run / "rollouts.jsonl").write_text("".join(f'{{"paid": {p}}}\n' for p in paid))
            for rate, value in zip(("2e-5", "1e-4"), g):
                summary(self.folder / f"G-0-{rate}-2/dev-2", value, value)
            report = rates.main([str(self.folder)])
            self.assertEqual(report, json.loads((self.folder / "rates.json").read_text()))
            broken = [rule for rule, kept in report["2e-5 for E and R is"].items() if not kept]
            self.assertEqual(report["E and R"], "5e-6" if broken else "2e-5")
            return broken, report["G"]

        self.assertEqual(choice(), ([], "1e-4"))
        self.assertEqual(choice(fast=(52, 52), g=(40, 42)), (["more than 2 points above 5e-6"], "2e-5"))
        self.assertEqual(choice(slow=(30, 30), fast=(39, 60), before=(41, 52)), (["not below the start"], "1e-4"))
        self.assertEqual(choice(before=(52, 56.1)), (["at most 3 points below its best"], "1e-4"))
        self.assertEqual(choice(before=(52, 56)), ([], "1e-4"))
        self.assertEqual(choice(unpaid=0.8), (["under 80% of the prompts unpaid"], "1e-4"))
        self.assertEqual(choice(unpaid=0.79, g=(30, 39)), ([], "2e-5"))


class Training(Folder):
    """Fine-tuning, merging and RL of a tiny model, as in the study but for the engine and the grader."""

    base = None

    def setUp(self):
        super().setUp()
        self.weights = tiny(self.base, self.folder / "weights")
        # as on a GPU, only the answers' tokens go through the output layer
        patch = unittest.mock.patch("trl.trainer.utils._use_triton", lambda device: True)
        patch.start()
        self.addCleanup(patch.stop)

    def sft(self, *more):
        opts = sft.options(["--base", self.base, "--weights", self.weights, "--out", str(self.folder / "sft"), "--cpu",
                            "--batch", "8", "--rank", "4", "--lr", "1e-2", *more])
        return sft.build(opts), opts

    def rl(self, arm, name, *more, crash_at=None, finish=True):
        opts = grpo.options(["--arm", arm, "--base", self.base, "--weights", self.weights, "--tasks", str(TASKS),
                             "--steps", "4", "--save", "2", "--seed", "3", "--rank", "4", "--lr", "1e-2",
                             "--answer-tokens", "6", "--cpu", "--out", str(self.folder / name), *more])
        trainer = grpo.build(opts, Stub(crash_at))
        if finish:
            EndToken(trainer)
        trainer.train(resume_from_checkpoint=grpo.resume_point(opts.out))
        return trainer, grpo.audit(opts.out), rows(self.folder / name / "rollouts.jsonl")


class Shared:
    def test_fine_tuning_and_merge(self):
        import torch
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        data = self.folder / "data.jsonl"
        data.write_text("".join(json.dumps(row) + "\n" for row in rows(SFT_DATA)[::700]))
        trainer, opts = self.sft("--data", str(data), "--epochs", "2")
        batch = next(iter(trainer.get_train_dataloader()))
        expected = {tuple(e["input_ids"]): e["labels"] for e in (
            models.example(trainer.processing_class, row["messages"]) for row in rows(data))}
        for ids, mask, labels in zip(batch["input_ids"], batch["attention_mask"], batch["labels"]):
            length = int(mask.sum())
            self.assertEqual(labels[:length].tolist(), expected[tuple(ids[:length].tolist())])
            self.assertTrue((labels[length:] == -100).all())
        trainer.train()
        checkpoints = job.Job(None).checkpoints(self.folder / "sft")
        self.assertEqual(len(checkpoints), 2)
        losses = [row["loss"] for row in trainer.state.log_history if "loss" in row]
        self.assertTrue(all(loss == loss for loss in losses))

        hashes = merge.merge(self.weights, checkpoints[-1], self.folder / "merged")
        self.assertEqual(hashes, merge.merge(self.weights, checkpoints[-1], self.folder / "again"))
        load = lambda folder: AutoModelForCausalLM.from_pretrained(folder, dtype=torch.float32).eval()
        ids = batch["input_ids"][:2]
        with torch.no_grad():
            merged = load(self.folder / "merged")(ids).logits
            adapted = PeftModel.from_pretrained(load(self.weights), checkpoints[-1]).merge_and_unload()(ids).logits
            before = load(self.weights)(ids).logits
        self.assertLess((merged - adapted).abs().max(), 0.05 * (before - adapted).abs().max())

    def test_reinforcement_learning(self):
        trainer, report, log = self.rl("E", "E")
        self.assertEqual((report["answers"], report["truncated"]), (4 * 64, 0))
        self.assertGreater(report["pass"], 0)
        self.assertTrue(all(row["paid"] == (row["category"] == "pass") for row in log))
        changed = [w.abs().max().item() for n, w in trainer.model.named_parameters() if "lora_B" in n]
        self.assertGreater(min(changed), 0)

    def test_padding_changes_nothing(self):
        import torch
        trainer, _, _ = self.rl("E", "E", "--steps", "1")
        ids = [models.prompt_ids(trainer.processing_class, row["prompt"]) + [50, 60, 70, 80]
               for row in trainer.train_dataset]
        longest = max(map(len, ids))
        self.assertGreater(longest, min(map(len, ids)))
        padded = torch.tensor([[0] * (longest - len(row)) + row for row in ids])
        mask = torch.tensor([[0] * (longest - len(row)) + [1] * len(row) for row in ids])
        score = lambda i, m: trainer._get_per_token_logps_and_entropies(trainer.model, i, m, 4)[0]
        with torch.no_grad():
            batch = score(padded, mask)
            alone = torch.cat([score(torch.tensor([row]), torch.ones(1, len(row), dtype=int)) for row in ids])
        self.assertLess((batch - alone).abs().max(), 1e-4)

    def line(self, name, *more):
        return ["--arm", "E", "--base", self.base, "--weights", self.weights, "--tasks", str(TASKS), "--steps", "4",
                "--lr", "2e-2", "--rank", "4", "--answer-tokens", "6", "--out", str(self.folder / name), *more]

    def engine_check(self, engine, name):
        with with_engine(engine):
            return check_engine.main(self.line(name, "--seed", "5"), Stub())

    def test_engine_check(self):
        engines = []

        class Kept(Engine):
            def __init__(this, *args, **kwargs):
                super().__init__(*args, **kwargs)
                engines.append(this)

        (self.folder / "check").mkdir()
        (self.folder / "check/rollouts.jsonl").write_text("left by a check that was cut off")
        report = self.engine_check(Kept, "check")
        self.assertTrue(report["ok"], report)
        self.assertEqual([engines[0].settings[name] for name in ("seed", "max_lora_rank")], [5, 4])
        self.assertGreater(report["seconds_per_step"], 0)
        self.assertLess(report["gap"], 1e-4)
        self.assertEqual(len(set(engines[0].paths)), 4)
        self.assertFalse(any(Path(path).exists() for path in engines[0].paths[:-1]))
        self.assertFalse(self.engine_check(Deaf, "deaf")["ok"])

    def exact_check(self, weights, engine=Engine, *more):
        prompts, out = self.folder / "prompts.jsonl", self.folder / "exact.json"
        prompts.write_text("".join(json.dumps({"messages": row["messages"][:-1]}) + "\n" for row in rows(SFT_DATA)[:9]))
        with with_engine(engine), unittest.mock.patch.object(check_exact, "ANSWERS", 4):
            check_exact.main(["--base", self.base, "--weights", weights, "--prompts", str(prompts), "--out", str(out),
                              *more])
        return json.loads(out.read_text())

    def test_exact_check(self):
        report = self.exact_check(self.weights)
        self.assertEqual((report["ok"], report["answers"], report["tokens"]), (True, 4, 4 * models.ANSWER_TOKENS))
        self.assertLess(report["gap"], 1e-4)
        self.rl("E", "E", "--steps", "2")
        adapter = "--adapter", str(self.folder / "E/checkpoint-2")
        self.assertLess(self.exact_check(self.weights, Engine, *adapter)["gap"], 1e-4)
        report = self.exact_check(self.weights, Deaf, *adapter)
        self.assertEqual((report["ok"], abs(report["signed"]) <= report["gap"]), (False, True))


class Qwen3(Shared, Training):
    base = "qwen3-4b"


class Granite(Shared, Training):
    base = "granite-4.2-3b"


class Lfm3(Shared, Training):
    base = "lfm3-1.7b"

    def test_a_model_that_vllm_reads_in_another_way_is_found(self):
        settled = models.settle_positions(self.weights, self.folder / "settled")

        class Published(Engine):
            def __init__(this, model, **kwargs):
                super().__init__(settled)

        self.assertFalse(self.exact_check(self.weights, Published)["ok"])
        self.assertTrue(self.exact_check(settled, Published)["ok"])

    def test_arms_of_a_seed_get_the_same_tasks(self):
        logs = {arm: self.rl(arm, arm)[2] for arm in "RSN"}
        self.assertEqual(len({tuple((r["step"], r["task"], r["sample"]) for r in log) for log in logs.values()}), 1)
        self.assertTrue(all(r["paid"] == r["real"] for r in logs["R"]))
        self.assertEqual({r["paid"] for r in logs["S"]}, {-1.0})  # none of a random model's answers has a code block
        self.assertNotEqual([r["paid"] for r in logs["N"]], [float(r["category"] == "pass") for r in logs["N"]])
        log = self.folder / "R/rollouts.jsonl"
        log.write_text(re.sub('"paid": [01].0', '"paid": 0.5', log.read_text(), count=1))
        with self.assertRaises(SystemExit):
            grpo.audit(self.folder / "R")

    def test_a_run_that_stopped_continues(self):
        whole = self.rl("E", "whole")[2]
        with self.assertRaises(RuntimeError):
            self.rl("E", "stopped", crash_at=4)
        self.assertEqual(rows(self.folder / "stopped/rollouts.jsonl")[-1]["step"], 3)
        with open(self.folder / "stopped/rollouts.jsonl", "a") as f:
            f.write('{"step": 4, "ta')
        for _ in range(2):  # the second time there is nothing left to do
            self.assertEqual(self.rl("E", "stopped")[2], whole)

    def test_a_run_with_vllm_continues_with_its_adapter(self):
        with with_engine(Engine):
            with self.assertRaises(RuntimeError):
                grpo.main(self.line("run", "--save", "2"), Stub(crash_at=3))
            grpo.main(self.line("run", "--save", "2"), Stub())
        history = [row for row in rows(self.folder / "run/history.jsonl") if "loss" in row]
        self.assertEqual([row["step"] for row in history], [1, 2, 3, 4])
        self.assertLess(max(row[grpo.GAP] for row in history), 1e-4)

    def test_a_run_that_broke_a_limit_stays_stopped(self):
        class Overloaded(Stub):
            def verdicts(self, task_ids, texts):
                return [{"category": "timeout", "real": False}] * len(texts)

        with with_engine(Apart), unittest.mock.patch.object(grpo, "WINDOW", 3):
            for grader in (Stub(), Stub(crash_at=1)):  # the second time it does not even start
                with self.assertRaisesRegex(SystemExit, "stopped: sampling/sampling_logp_difference/mean is 0.05"):
                    grpo.main(self.line("apart", "--save", "1"), grader)
        self.assertEqual(rows(self.folder / "apart/rollouts.jsonl")[-1]["step"], 3)
        with self.assertRaisesRegex(SystemExit, "64 of 256 answers have no result on the real map"):
            grpo.main(self.line("overloaded", "--cpu"), Overloaded())

    def test_number_format_of_vllm(self):
        for bits, wanted in (("16", None), ("32", "float32")):
            opts = grpo.options(self.line("run", "--bits", bits, "--seed", "7"))
            settings = grpo.start_engine(dict, opts, model="weights", seed=0)
            self.assertEqual((settings["seed"], settings.get("dtype"), settings["model"]), (7, wanted, "weights"))
            self.assertEqual(models.precision(False, int(bits))["bf16"], bits == "16")

    def test_answers_that_never_end_are_marked(self):
        self.assertEqual(self.rl("E", "E", finish=False)[1]["truncated"], 1)

    def test_correct_programs_as_training_data(self):
        keep = self.folder / "keep.txt"
        keep.write_text("rl-li-0001\nrl-li-0002\n")
        trainer, _ = self.sft("--tasks", str(TASKS), "--keep", str(keep), "--limit", "5")  # more than there are
        text = trainer.processing_class.decode(trainer.train_dataset[0]["input_ids"])
        self.assertEqual(len(trainer.train_dataset), 2)
        self.assertIn(models.load_tasks([TASKS], keep)[0].interpretations[0].program, text)
        self.assertEqual(len(self.sft("--data", str(SFT_DATA), "--limit", "5")[0].train_dataset), 5)

    def test_answers_and_their_scores(self):
        from geoql_env import prompt
        tokenizer, tasks = models.load_tokenizer(self.base), models.load_tasks([TASKS])[:3]
        chats = [prompt.messages(task, "single_shot", 0) for task in tasks]
        (self.folder / "prompts.jsonl").write_text("".join(
            json.dumps({"task": task.id, "messages": chat}) + "\n" for task, chat in zip(tasks, chats)))
        golds = {tuple(models.prompt_ids(tokenizer, chat)): models.example(
            tokenizer, chat + [{"role": "assistant", "content": models.gold_answer(task)}])["labels"]
            for task, chat in zip(tasks, chats)}
        self.rl("E", "E", "--steps", "2")
        adapter, seeds, used = str(self.folder / "E/checkpoint-2"), [], []
        merge.merge(self.weights, adapter, self.folder / "merged")
        weights = lambda folder: Path(folder, "model.safetensors").read_bytes()

        class LLM:
            def __init__(this, model, max_lora_rank=None, **kwargs):
                this.model = weights(model), max_lora_rank

            def generate(this, prompts, params, lora_request):
                used.append((*this.model, lora_request and lora_request.path))
                for prompt, wanted in zip(prompts, params, strict=True):
                    seeds.extend((wanted.temperature, wanted.seed + k) for k in range(wanted.n))
                    ids = [i for i in golds[tuple(prompt["prompt_token_ids"])] if i != -100]
                    yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=ids, finish_reason="stop")] + [
                        SimpleNamespace(token_ids=ids[4:9], finish_reason="length")] * (wanted.n - 1))

        line = ["--base", self.base, "--weights", self.weights, "--adapter", adapter, "--greedy",
                "--prompts", str(self.folder / "prompts.jsonl")]
        with with_engine(LLM):
            answers.main([*line, "--merge", "--out", str(self.folder / "merged-dev")])
            answers.main([*line, "--samples", "4", "--out", str(self.folder / "dev")])
        served = weights(self.weights), 4, adapter
        self.assertEqual(used, [(weights(self.folder / "merged"), None, None), served, served])
        greedy, samples = rows(self.folder / "dev-greedy.jsonl"), rows(self.folder / "dev-t1.jsonl")
        self.assertEqual([r["response"] for r in greedy], [models.gold_answer(task) for task in tasks])
        self.assertEqual([r["opens"] for r in samples], [True, False, False, False] * 3)
        self.assertEqual([(r["task"], r["epoch"]) for r in samples], [(t.id, k) for t in tasks for k in (1, 2, 3, 4)])
        self.assertEqual(len(set(seeds)), 3 + 12)

        with unittest.mock.patch("env_grade.Grader", lambda tasks: SimpleNamespace(
                tasks={task.id: task for task in tasks}, verdicts=Stub().verdicts)):
            (self.folder / "tasks").mkdir()
            for task in tasks:
                (self.folder / "tasks" / f"{task.id}.yaml").write_text((TASKS / f"{task.id}.yaml").read_text())
            line = ["--tasks", str(self.folder / "tasks"), "--keep", str(self.folder / "kept.txt")]
            score.main([str(self.folder / "dev-t1.jsonl"), *line])
            summary = json.loads((self.folder / "dev-t1-summary.json").read_text())
            self.assertEqual((summary["answers"], summary["opens"], summary["cut"]), (12, 25, 75))
            self.assertEqual(summary["tasks"]["tasks"], 3)
            (self.folder / "short.jsonl").write_text((self.folder / "dev-t1.jsonl").read_text().partition("\n")[2])
            with self.assertRaises(SystemExit):
                score.main([str(self.folder / "short.jsonl"), *line])


class Jobs(Folder):
    """The job script with a stand-in for Python that only writes the files of each command."""

    LINE = ["sft:lfm3-1.7b", "start:lfm3-1.7b", "keep:lfm3-1.7b", "arms:lfm3-1.7b", "E:lfm3-1.7b:0:5e-6:600",
            "S:lfm3-1.7b:0:5e-6:150", "G:lfm3-1.7b:0:1e-4:2"]
    STAND_IN = """#!{python}
import json, pathlib, sys
args = sys.argv[1:]
value = lambda name: args[args.index(name) + 1]
with open("calls.txt", "a") as f:
    f.write(" ".join(args) + "\\n")
if pathlib.Path("broken").exists() and args[0].endswith("score.py"):
    sys.exit("engine lost")
if args[0].endswith(("sft.py", "grpo.py", "check_engine.py")):
    for step in ("10", "75", "150", "300", "450", "600"):
        folder = pathlib.Path(value("--out"), "checkpoint-" + step)
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("adapter_config.json", "adapter_model.safetensors", "optimizer.pt"):
            (folder / name).write_text(step)
elif "--keep" in args:
    share = 9.9 if pathlib.Path("few").exists() else 10
    pathlib.Path(args[1].replace(".jsonl", "-summary.json")).write_text(json.dumps(
        dict(signal_e=share, signal_r=50, e_and_r_differ=30)))
elif "--best" in args:
    pathlib.Path(value("--best")).write_text("checkpoint-150-greedy\\n")
elif args[0].endswith("merge.py"):
    pathlib.Path(args[3]).mkdir(parents=True)
"""

    def job(self, *line, root=None):
        root = root or self.folder
        stand_in = self.folder / "python"
        stand_in.write_text(self.STAND_IN.format(python=sys.executable))
        stand_in.chmod(0o755)
        calls = root / "calls.txt"
        calls.unlink(missing_ok=True)
        with unittest.mock.patch.object(job, "Job", lambda opts: Real(opts, root, str(stand_in))):
            try:
                job.main(list(line))
            finally:
                self.calls = calls.read_text().splitlines() if calls.exists() else []

    def test_stages_resume_and_list_their_outputs(self):
        line = ["check:lfm3-1.7b", *self.LINE]
        (self.folder / "broken").touch()
        with self.assertRaises(SystemExit):
            self.job(*line)
        self.assertIn("rl/score.py", self.calls[-1])
        self.assertIn("logs/lfm3-1.7b.check.dev.score.log", (self.folder / "out/manifest.sha256").read_text())
        calls = self.calls
        (self.folder / "broken").unlink()
        self.job(*line)
        self.assertIn("rl/score.py", self.calls[0])
        count = lambda part, script: sum(call.startswith(f"rl/{script}.py") for call in part)
        self.assertEqual([count(calls, script) for script in ("check_exact", "check_engine")], [2, 1])
        self.assertEqual([count(self.calls, script) for script in ("check_exact", "check_engine", "merge")], [2, 1, 1])
        self.assertEqual(count(self.calls, "grpo"), 3 + 1 + 1)
        self.assertEqual(count(self.calls, "answers"), 6 + 1 + 1 + 4 + 1 + 1)
        self.assertFalse([call for call in self.calls if str(self.folder) in call])
        self.assertEqual({task for call in calls + self.calls if "--tasks" in call
                          for task in re.findall(r"geoql-env/\S+|benchmark\S+", call)}, {
            "geoql-env/data/rl-tasks/train", "geoql-env/data/rl-tasks/dev/gg-guernsey-jersey",
            "geoql-env/data/rl-tasks/dev/tl-timor-leste", "benchmark:test"})
        scripts = {"sft": sft, "merge": merge, "answers": answers, "score": score, "grpo": grpo, "check_engine": grpo,
                   "check_exact": check_exact}
        for call in calls + self.calls:
            script, *args = call.split()
            if script.startswith("rl/"):
                scripts[Path(script).stem].options(args)  # exits if the script does not know an option
        out = self.folder / "out"
        self.assertEqual((out / "lfm3-1.7b/sft/adapter/adapter_model.safetensors").read_text(), "150")
        adapters = {str(path.parent.relative_to(out / "lfm3-1.7b")): path.read_text()
                    for path in out.glob("lfm3-1.7b/*-*-*-*/adapter-*/adapter_model.safetensors")}
        self.assertEqual(adapters, {
            **{f"E-0-5e-6-600/adapter-{step}": str(step) for step in (150, 300, 450, 600)},
            "S-0-5e-6-150/adapter-150": "150", "G-0-1e-4-2/adapter-2": "600"})
        listed = {line.split("  ")[1] for line in (out / "manifest.sha256").read_text().splitlines()}
        self.assertIn("lfm3-1.7b/E-0-5e-6-600/adapter-450/adapter_model.safetensors", listed)
        self.assertIn("lfm3-1.7b.sft.checkpoint-75.log", {Path(name).name for name in listed})
        self.assertFalse([name for name in listed if "checkpoint-" in str(Path(name).parent)])
        self.assertEqual(list(out.rglob("optimizer.pt")), [])
        self.job(*line)
        self.assertEqual(self.calls, [])

    def test_another_machine_continues_with_a_copy_of_out(self):
        self.job(*self.LINE)
        other = self.folder / "other"
        shutil.copytree(self.folder / "out", other / "out", ignore=shutil.ignore_patterns("checkpoint-*[0-9]"))
        self.job(*self.LINE, root=other)
        self.assertEqual([call.split()[0] for call in self.calls], ["rl/merge.py"])
        self.assertEqual((other / "out/manifest.sha256").read_text(), (self.folder / "out/manifest.sha256").read_text())

    def test_a_mark_is_for_one_command(self):
        self.job("start:lfm3-1.7b")
        with self.assertRaisesRegex(SystemExit, "prompts.dev was done with other arguments"):
            self.job("start:lfm3-1.7b", "--dev", "dev/tl-timor-leste")
        self.job("start:lfm3-1.7b", "E:lfm3-1.7b:0:5e-6:150", "--bits", "32")
        self.assertEqual([call.split()[0] for call in self.calls], [
            "rl/check_engine.py", "rl/check_exact.py", "rl/grpo.py", "rl/answers.py", "rl/score.py"])
        self.assertEqual(["--bits 32" in call for call in self.calls], [True, False, True, False, False])
        self.assertTrue((self.folder / "out/lfm3-1.7b/E-0-5e-6-150-32bit/adapter-150").is_dir())

    def test_a_model_with_too_few_tasks_to_learn_from(self):
        (self.folder / "few").touch()
        (self.folder / "out/lfm3-1.7b").mkdir(parents=True)
        for _ in range(2):
            with self.assertRaisesRegex(SystemExit, "STOPPED lfm3-1.7b: E's reward varies on 9.9%"):
                self.job("keep:lfm3-1.7b", "E:lfm3-1.7b:0:5e-6:150")
        self.assertEqual(self.calls, [])
        self.job("E:lfm3-1.7b:0:5e-6:150")
        self.assertEqual(self.calls[0].split()[0], "rl/grpo.py")

    def test_stages_that_do_not_exist(self):
        for stage in ("sft:qwen", "E:qwen3-4b", "merge:qwen3-4b", "sft:qwen3-4b:1:2:3"):
            with self.assertRaises(SystemExit):
                self.job(stage)
            self.assertEqual(self.calls, [])


Real = job.Job

if __name__ == "__main__":
    unittest.main()
