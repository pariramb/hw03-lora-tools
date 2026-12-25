"""Обучение адаптера LoRA / QLoRA / DoRA для Qwen3.5-0.8B.

Итоговый адаптер: python train.py --name final --limit 2000 --rank 16 --alpha 32
Остальные варианты: см. run_experiments.sh
"""
import argparse
import json
import random
import threading
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTConfig, SFTTrainer

from common import answer_text, build_prompt, load_base, load_tokenizer, pick_device, read_jsonl

# В Qwen3.5 18 слоёв Gated DeltaNet (in_proj_*, out_proj) и 6 слоёв обычного внимания (*_proj)
ATTENTION = ["in_proj_qkv", "in_proj_z", "out_proj", "q_proj", "k_proj", "v_proj", "o_proj"]
MLP = ["gate_proj", "up_proj", "down_proj"]


def add_no_tool_examples(rows, share, seed):
    """Добавляет примеры без нужного инструмента, чтобы их доля в наборе стала share.

    Из копии примера убираются все функции эталона, эталон становится пустым списком.
    Исходные примеры остаются в наборе.
    """
    rng = random.Random(seed)
    candidates = []
    for r in rows:
        used = {c["name"] for c in r["answers"]}
        rest = [t for t in r["tools"] if t["name"] not in used]
        if rest:
            candidates.append({"id": r["id"] + "_none", "query": r["query"], "tools": rest, "answers": []})
    n = round(len(rows) * share / (1 - share))
    result = rows + rng.sample(candidates, n)
    rng.shuffle(result)
    return result


class PeakMemory:
    """Пик занятой тензорами памяти. На CUDA точный, на MPS опрос каждые 5 мс (счётчика пика там нет)."""

    def __init__(self, device):
        self.device, self.peak, self.stop = device, 0, False

    def _poll(self):
        while not self.stop:
            self.peak = max(self.peak, torch.mps.current_allocated_memory())
            time.sleep(0.005)

    def __enter__(self):
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        elif self.device == "mps":
            self.thread = threading.Thread(target=self._poll, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop = True
        if self.device == "cuda":
            self.peak = torch.cuda.max_memory_allocated()
        elif self.device == "mps":
            self.thread.join()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="адаптер и stats.json сохранятся в runs/<name>")
    ap.add_argument("--train-file", default="data/train.jsonl")
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--targets", choices=["all", "attention"], default="all")
    ap.add_argument("--qlora", action="store_true")
    ap.add_argument("--dora", action="store_true")
    ap.add_argument("--no-tool-share", type=float, default=0.2)
    ap.add_argument("--limit", type=int, help="взять случайные N исходных примеров train")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--micro-batch", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8, help="эффективный размер батча")
    ap.add_argument("--save-steps", type=int, help="сохранять промежуточные адаптеры")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out = Path("runs") / args.name
    device = pick_device()
    tokenizer = load_tokenizer()

    rows = read_jsonl(args.train_file)
    if args.limit:
        rows = random.Random(args.seed).sample(rows, args.limit)
    if args.no_tool_share > 0:
        rows = add_no_tool_examples(rows, args.no_tool_share, args.seed)
    # Строковый формат prompt/completion: loss считается только по ответу, EOS добавляет TRL
    dataset = Dataset.from_list(
        [{"prompt": build_prompt(tokenizer, r), "completion": answer_text(r)} for r in rows]
    )

    torch.manual_seed(args.seed)
    model = load_base(device, quantize=args.qlora)
    model.config.use_cache = False
    if args.qlora:
        model = prepare_model_for_kbit_training(
            model, gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=args.alpha, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM",
        target_modules=ATTENTION + (MLP if args.targets == "all" else []), use_dora=args.dora,
    ))
    trainable, _ = model.get_nb_trainable_parameters()

    config = SFTConfig(
        output_dir=str(out / "checkpoints"),
        per_device_train_batch_size=args.micro_batch,
        gradient_accumulation_steps=args.batch // args.micro_batch,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        max_length=1536,
        train_sampling_strategy="group_by_length",
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        fp16=device == "cuda",
        bf16=False,
        logging_steps=10,
        save_strategy="steps" if args.save_steps else "no",
        save_steps=args.save_steps or 500,
        save_only_model=True,
        report_to="none",
        seed=args.seed,
        dataloader_pin_memory=device == "cuda",
        torch_empty_cache_steps=20,
    )
    trainer = SFTTrainer(model=model, args=config, train_dataset=dataset, processing_class=tokenizer)

    start = time.time()
    with PeakMemory(device) as mem:
        trainer.train()
    stats = {
        "name": args.name,
        "trainable_params": trainable,
        "train_minutes": round((time.time() - start) / 60, 1),
        "peak_memory_gb": round(mem.peak / 1024**3, 2),
        "device": device,
        "examples": len(rows),
        "steps": trainer.state.global_step,
        "args": vars(args),
        "log": trainer.state.log_history,
    }
    trainer.save_model(str(out / "adapter"))
    (out / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1))
    print({k: v for k, v in stats.items() if k not in ("log", "args")})


if __name__ == "__main__":
    main()
