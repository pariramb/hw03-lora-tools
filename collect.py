"""Собирает runs/*/stats.json и ответы на dev в experiments.csv."""
import csv
import json
from pathlib import Path

from score import read_jsonl, score

ref, _ = read_jsonl("data/dev.jsonl")
rows = []
for d in sorted(Path("runs").iterdir()):
    if not (d / "dev.jsonl").exists():
        continue
    stats = json.loads((d / "stats.json").read_text()) if (d / "stats.json").exists() else {}
    res = score(read_jsonl(d / "dev.jsonl")[0], ref)
    rows.append({
        "name": d.name,
        "trainable_params": stats.get("trainable_params", 0),
        "train_minutes": stats.get("train_minutes", 0),
        "peak_memory_gb": stats.get("peak_memory_gb", ""),
        "dev_accuracy": round(res["accuracy"], 4),
    })
    groups = " ".join(f"{k}={v[0]:.3f}" for k, v in res["by_group"].items())
    print(rows[-1], f"имена={res['name_accuracy']:.3f}", groups,
          "шагов", stats.get("steps", 0), "примеров", stats.get("examples", 0))
with open("experiments.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
