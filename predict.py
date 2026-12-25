"""Ответы модели на файл запросов (жадная генерация).

python predict.py --adapter <путь или id адаптера | none> --input data/test_inputs.jsonl --output test_answers.jsonl
"""
import argparse
import time

import torch

from common import build_prompt, load_base, load_tokenizer, parse_calls, pick_device, read_jsonl, write_jsonl


def few_shot_examples(train_path):
    """Три примера: один вызов, два вызова разных функций, нет подходящего инструмента."""
    by_id = {r["id"]: r for r in read_jsonl(train_path)}
    none = by_id["tr_3785"]
    used = {c["name"] for c in none["answers"]}
    none = {**none, "tools": [t for t in none["tools"] if t["name"] not in used], "answers": []}
    return [by_id["tr_0081"], by_id["tr_4511"], none]


@torch.inference_mode()
def generate(model, tokenizer, prompts, batch_size=16, max_new_tokens=512):
    """Батчи собираются из близких по длине промптов; порядок ответов исходный."""
    tokenizer.padding_side = "left"
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        enc = tokenizer([prompts[i] for i in idx], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                             max_new_tokens=max_new_tokens, eos_token_id=tokenizer.eos_token_id,
                             pad_token_id=tokenizer.pad_token_id)
        texts = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, t in zip(idx, texts):
            out[i] = t
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="путь или id адаптера; none = базовая модель")
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--few-shot", metavar="TRAIN_JSONL",
                    help="добавить в промпт три примера из train (замер базовой модели)")
    ap.add_argument("--quantize", action="store_true", help="базовая модель в 4 битах, для адаптера QLoRA")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, help="взять только первые N строк")
    ap.add_argument("--raw", help="куда сохранить сырые тексты модели")
    args = ap.parse_args()

    rows = read_jsonl(args.input)[:args.limit]
    shots = few_shot_examples(args.few_shot) if args.few_shot else []
    tokenizer = load_tokenizer()
    model = load_base(pick_device(), quantize=args.quantize)
    if args.adapter.lower() != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    t0 = time.time()
    texts = generate(model, tokenizer, [build_prompt(tokenizer, r, shots) for r in rows], args.batch_size)
    write_jsonl(args.output, [{"id": r["id"], "calls": parse_calls(t)} for r, t in zip(rows, texts)])
    if args.raw:
        write_jsonl(args.raw, [{"id": r["id"], "text": t} for r, t in zip(rows, texts)])
    print(f"{len(rows)} ответов за {(time.time() - t0) / 60:.1f} мин -> {args.output}")


if __name__ == "__main__":
    main()
