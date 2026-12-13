# Извлечение цены из диалогов Авито

Проект предсказывает максимальную цену, которую покупатель обозначил как приемлемую. В корне ожидаются исходные `data/train.csv`, `data/val.csv` и `data/test.csv`. Очистка создаёт копии в `cleaned_data/` и не изменяет исходные файлы.

## Структура

- `data/` — исходные CSV.
- `clean_data.py` — очистка данных и исправление размеченных аномалий по правилам EDA-ноутбуков.
- `cleaned_data/` — обработанные CSV, используемые моделями.
- `models/classic_ML/` — генерация ценовых кандидатов, LightGBM и ансамбли.
- `models/token_classification/` — BIO-разметка и token classification на `cointegrated/rubert-tiny2` с LoRA.
- `notebooks/EDA/` — разведочный анализ.

## Окружение

На macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

В Windows PowerShell:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Для token classification при первом запуске скачивается `cointegrated/rubert-tiny2`; последующие запуски используют кэш Hugging Face.

## Подготовка данных и запуск

Положите исходные файлы в `data/` и из корня проекта выполните:

```bash
python clean_data.py
```

Скрипт создаст `cleaned_data/train.csv`, `cleaned_data/val.csv` и `cleaned_data/test.csv`. Оба решения читают данные из `cleaned_data/`.

### Classic ML

Полный запуск начинает подбор Optuna с нуля, оценивает варианты на val и сохраняет предсказания test:

```bash
python models/classic_ML/run_ranker.py --mode fresh --trials 100 --timeout 1800
```

`--mode resume` продолжает сохранённое исследование; `--mode best` использует `best_config.json`, если подбор уже выполнялся. Результаты и артефакты находятся в `models/classic_ML/output/`: `answer.csv`, конфигурация Optuna и CSV с примерами ошибок по категориям.

### Token classification

Обычный запуск обучает модель только на train, на каждой эпохе оценивает её на val, выбирает порог и правило декодирования по macro-F1, применяет early stopping и сохраняет лучший train-only чекпойнт:

```bash
python models/token_classification/run_token_classification.py --mode fresh --epochs 10 --max-length 256 --stride 64
```

Метрики по вертикалям, macro-F1 и счётчики ошибок выводятся в консоль и сохраняются в `models/token_classification/output/validation_summary.json`. Чекпойнт `train_model/` можно продолжить с `--mode resume`.

Флаг `--fit-on-validation` дополнительно обучает отдельную `validation_model` только на val — столько эпох, сколько выбрал early stopping на этапе train — и создаёт `answer.csv` для test:

```bash
python models/token_classification/run_token_classification.py --mode fresh --epochs 10 --max-length 256 --stride 64 --fit-on-validation
```

`validation_model/` видела метки val при обучении, поэтому оценивать её на той же val нельзя. Метрики в `validation_summary.json` относятся к модели, обученной на train до этого дополнительного этапа.

По умолчанию token classification использует LoRA. `--full-finetune` включает полное дообучение. Порог остановки задаёт `--patience`; параметры `--lr-patience`, `--lr-factor` и `--min-learning-rate` управляют `ReduceLROnPlateau`.

## Используемые модели и результат

- **Classic ML** сначала извлекает ценовые кандидаты регулярными выражениями и формирует для них числовые, контекстные и TF-IDF признаки. Кандидатов ранжируют LightGBM и логистическая регрессия; скрипт сравнивает LightGBM, их смесь, LightGBM второго уровня и смесь второго уровня с базовыми моделями. Лучший результат показал classic_ML: macro-F1 `0.86081` (Goods `0.918`, Realty `0.914`, Services `0.686`, Transport `0.926`).
- **Token classification** использует предобученный `cointegrated/rubert-tiny2` с токенными метками BIO: `O`, `B-PRICE`, `I-PRICE`. По умолчанию энкодер дообучается через LoRA в query/value слоях внимания, а классификационная голова обучается полностью. Модель размечает ценовой фрагмент в сериализованном диалоге со сторонами покупателя и продавца.

## Как проверялось качество

В обоих решениях качество до предсказания test проверяется на отложенной `val` по точному совпадению текста цены и macro-F1 по четырём вертикалям.

- **Classic ML:** Optuna максимизирует macro-F1 на val; early stopping использует val, затем скрипт печатает F1 для вертикалей и разбирает ошибки на `false_price`, `missed_price`, `wrong_price` и `gold_not_in_candidates`. Примеры диалогов и кандидатов сохраняются в `models/classic_ML/output/errors/`. Для сравнения финальных вариантов также печатается out-of-fold macro-F1 на объединённых train+val.
- **Token classification:** после каждой эпохи скрипт проверяет варианты порога и декодирования на val, выбирает лучший macro-F1, печатает F1 по вертикалям и категории ошибок, включая пропущенные цены и случаи, где золотой фрагмент не совпал с извлечённым. Early stopping и снижение learning rate также контролируются по val.

В сохранённой проверке token classification macro-F1 на val составил `0.7699`; по Services результат заметно ниже остальных вертикалей (`0.5432`), поэтому для этой вертикали особенно полезен отдельный разбор ошибок.

## Пример ошибки, которая подсказала, как увеличить итоговую метрику

Пример ошибки, повлиявшей на доработку Classic ML: парсер некорректно обрабатывал числа, в которых апостроф разделяет тысячи, и мог выделить только часть суммы. Тогда правильной цены не было среди кандидатов, и ранкер не мог её предсказать. После исправления парсер стал распознавать такую запись целиком. На отложенной выборке `val` число диалогов с ценой, отсутствовавшей среди кандидатов, сократилось с 40 до 5. В итоге после исправления этой ошибки Макро-F1 на test вырос с 0.82 до 0.85.
