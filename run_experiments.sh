#!/usr/bin/env bash
# Итоговый адаптер, сравнение вариантов в равных условиях (500 примеров: 400 исходных + 100 без
# инструмента, одна эпоха, один seed) и ответы на dev и test.
# Обучение идёт строго по очереди, чтобы время и память были сравнимы; генерация параллельно.
set -euo pipefail
cd "$(dirname "$0")"
JOBS=${JOBS:-1}   # сколько процессов генерации запускать сразу; на T4 оставьте 1

run() {  # имя, ключи train.py
  [ -f "runs/$1/stats.json" ] || python train.py --name "$@"
}

run final          --limit 2000 --rank 16 --alpha 32
run lora_r16_all   --limit 400 --rank 16 --alpha 32
run lora_r8_all    --limit 400 --rank 8  --alpha 16
run lora_r16_attn  --limit 400 --rank 16 --alpha 32 --targets attention
run qlora_r16_all  --limit 400 --rank 16 --alpha 32 --qlora

mkdir -p runs/base_zero_shot runs/base_3_shot
DEV="--input data/dev.jsonl"
TEST="--input data/test_inputs.jsonl"
xargs -P "$JOBS" -L 1 python predict.py <<EOF
--adapter runs/final/adapter $TEST --output test_answers.jsonl --raw runs/final/test_raw.jsonl
--adapter none $TEST --output test_answers_base.jsonl
--adapter runs/final/adapter $DEV --output runs/final/dev.jsonl
--adapter runs/lora_r16_all/adapter $DEV --output runs/lora_r16_all/dev.jsonl
--adapter runs/lora_r8_all/adapter $DEV --output runs/lora_r8_all/dev.jsonl
--adapter runs/lora_r16_attn/adapter $DEV --output runs/lora_r16_attn/dev.jsonl
--adapter runs/qlora_r16_all/adapter --quantize $DEV --output runs/qlora_r16_all/dev.jsonl
--adapter none $DEV --output runs/base_zero_shot/dev.jsonl
--adapter none --few-shot data/train.jsonl $DEV --output runs/base_3_shot/dev.jsonl
EOF

for d in runs/*/; do
  python score.py --pred "$d/dev.jsonl" --ref data/dev.jsonl --errors "$d/errors.jsonl" > "$d/score.txt"
done
python collect.py
