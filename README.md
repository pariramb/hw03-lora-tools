# ДЗ 3. LoRA для вызова инструментов, Qwen3.5-0.8B

**Пигунова Яна Витальевна, группа M05-205**

Адаптер: ADAPTER_LINK

Отчёт: [report.md](report.md), таблица вариантов: [experiments.csv](experiments.csv).

## Установка

Python 3.11. Файлы `train.jsonl`, `dev.jsonl`, `test_inputs.jsonl` из материалов задания положите в `data/`.

```bash
pip install -r requirements.txt
```

## Обучение итогового адаптера

```bash
python train.py --name final --limit 2000
```

Адаптер появится в `runs/final/adapter`, время и память в `runs/final/stats.json`.

## Ответы модели

```bash
python predict.py --adapter ADAPTER_ID --input data/test_inputs.jsonl --output test_answers.jsonl
python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
```

## Сравнение вариантов

```bash
./run_experiments.sh   # замеры базовой модели и четыре варианта адаптера
python collect.py      # собирает experiments.csv
```

## Файлы

- `common.py`: промпт, разбор ответа, загрузка модели
- `train.py`: LoRA, QLoRA и DoRA, добавление примеров без инструмента
- `predict.py`: жадная генерация, ключ `--few-shot data/train.jsonl` добавляет три примера
- `score.py`: метрика курса без изменений
