# Price extraction

Проект извлекает из анонимизированных переписок цену, приемлемую для покупателя. Входные диалоги положите в `data/`, очищенные копии создаются в `cleaned_data/`. Исходные CSV скрипты очистки не перезаписывают.

## Структура

- `data/` — создайте и положите в неё исходные `train.csv`, `val.csv`, `test.csv`.
- `clean_data.py` — очистка и коррекция таргетов по правилам EDA-ноутбуков.
- `cleaned_data/` — результат очистки, вход для моделей.
- `notebooks/EDA/` — разведочный анализ выборок.
- `model_testing/classic_ML/` — генерация ценовых кандидатов и LightGBM-ранкер.
- `model_testing/token_classification/` — BIO-разметка, BERT token classification с LoRA, оценка и предсказания.

## Подготовка окружения

Активируйте Conda-окружение с PyTorch, совместимым с вашей версией CUDA, затем установите остальные зависимости:

```powershell
conda activate mirea-torch
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available(), torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

При первом запуске token classification модель `cointegrated/rubert-tiny2` загружается из Hugging Face и далее берётся из локального кэша.

## Очистка данных

Запускайте из корня проекта:

```powershell
python clean_data.py
```

Скрипт сохраняет `train.csv`, `val.csv` и `test.csv` в `cleaned_data/`.

## Token classification

Обычный запуск обучает модель только на train, оценивает её на val, подбирает порог и правило декодирования, затем сохраняет train-only чекпойнт:

```powershell
python model_testing\token_classification\run_token_classification.py --mode fresh --epochs 10 --max-length 256 --stride 64
```

По умолчанию используется `cointegrated/rubert-tiny2` и LoRA. `--full-finetune` отключает LoRA. Для продолжения обучения с последнего train-only чекпойнта используйте `--mode resume`; при необходимости путь можно задать через `--checkpoint`.

Флаг `--fit-on-validation` запускает отдельное обучение `validation_model` только на val. Число эпох берётся из лучшей эпохи, выбранной early stopping при обучении на train. После этого модель делает предсказания для test:

```powershell
python model_testing\token_classification\run_token_classification.py --mode fresh --epochs 10 --max-length 256 --stride 64 --fit-on-validation
```

Основные параметры:

- `--model` — Hugging Face модель; по умолчанию `cointegrated/rubert-tiny2`.
- `--patience` — число эпох без улучшения val macro-F1 до остановки.
- `--lr-patience`, `--lr-factor`, `--min-learning-rate` — параметры `ReduceLROnPlateau`.
- `--dropout` — dropout энкодера и классификационной головы.
- `--lora-rank`, `--lora-alpha`, `--lora-dropout` — параметры LoRA.
- `--batch-size`, `--max-length`, `--stride` — размер батча и параметры окон токенизации.

В `model_testing/token_classification/output/` сохраняются `train_model/`, `validation_model/`, `answer.csv` и `validation_summary.json`. `train_model/` обучается только на train и подходит для resume с оценкой на val. `validation_model/` обучается только на val; метрики val для этой модели не считаются, поскольку она видела эти метки при обучении.

Метрики val печатаются по четырём вертикалям и macro-F1. Также печатаются категории верных ответов и ошибок, включая случаи, где целевой фрагмент не найден в кандидатах.

## Classic ML

Ранкер использует очищенные данные из `cleaned_data/`:

```powershell
python model_testing\classic_ML\run_ranker.py
```

Скрипт печатает метрики и разбор ошибок на val, а предсказания сохраняет в `model_testing/classic_ML/output/answer.csv`.
