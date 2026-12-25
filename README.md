# ДЗ 3. LoRA для вызова инструментов, Qwen3.5-0.8B

**Пигунова Яна Витальевна, группа M05-206Б**

Адаптер: [adapter.zip](https://github.com/GITHUB_USER/hw03-lora-tools/releases/download/v1.0/adapter.zip) в [релизе v1.0](https://github.com/GITHUB_USER/hw03-lora-tools/releases/tag/v1.0)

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

Скачайте адаптер, он распакуется в папку `adapter`:

```bash
curl -L -o adapter.zip https://github.com/GITHUB_USER/hw03-lora-tools/releases/download/v1.0/adapter.zip
unzip adapter.zip
```

```bash
python predict.py --adapter adapter --input data/test_inputs.jsonl --output test_answers.jsonl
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
