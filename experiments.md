# Воспроизведение дополнительных экспериментов

Подготовьте данные и установите зависимости по [инструкции в README](README.md#воспроизведение). Все команды выполняются из корня проекта после `uv sync --locked --python 3.11 --extra gpu --extra stacking`.

## Запуск с исходными CSV

Для этих экспериментов достаточно файлов из `data/`. При первом запуске нейросетевых моделей базовые веса загружаются с Hugging Face.

### Контекстные правила

```bash
uv run --no-sync python -B -m experiments.baselines context_rules
```

### Ансамбль bge-m3, Qwen2.5-7B и T-lite

```bash
uv run --no-sync python -B -m submission.llm_stack --mode train
```

Для сохранения промежуточных прогнозов используйте первую команду следующего раздела.

### Стек с дополнительными моделями

Первые четыре команды последовательно подготавливают прогнозы. Последняя обучает стек на CPU и сохраняет `answer.csv` и `metrics.json` в `artifacts/extended/`.

```bash
uv run --no-sync python -B -m experiments.llm llm_ensemble --resume
uv run --no-sync python -B -m experiments.encoders ruroberta_cv
uv run --no-sync python -B -m src.jobs.extended.verifier
uv run --no-sync python -B -m src.jobs.extended.reranker
uv run --no-sync python -B -m submission.extended_stack --output artifacts/extended
```

### Повторная проверка спорных цен

Две лучшие суммы и `NONE` сравниваются по оценкам Qwen, сохранённым на предыдущем этапе.

```bash
uv run --no-sync python -B -m submission.review --jobs 4 --output artifacts/review
```

### Оценка каскада моделей

Если прогнозов ещё нет, выполните первую команду из раздела [«Стек с дополнительными моделями»](#стек-с-дополнительными-моделями). Для [проверки каскада](README.md#направления-дальнейших-исследований) на шести разбиениях нужны прогнозы ансамбля и токенизатор bge-m3 из `artifacts/llm_stack/`. Метрики сохраняются в `artifacts/cascade.json`.

```bash
uv run --no-sync python -B -m experiments.cascade --repeat --jobs 4 --export artifacts/cascade/answer.csv
```

## Запуск по сохранённым результатам

Для этих команд нужны сохранённые веса или прогнозы. Они не входят в репозиторий и не создаются автоматически.

### Повторная сборка ответа

После полного запуска итогового решения сохранённые прогнозы из `artifacts/` позволяют повторить проверку на `val` и получить `results/answer.csv` на CPU.

```bash
uv run --no-sync python -B -m submission.qwen_presence --mode cached --source artifacts --data data --output results
```

SHA-256 отправленного файла равен `cbb05914e806a751c0a65c7181a7ab6ab0c92086b31b5a7e1257cfc5946245df`.

### Предыдущие решения

Вместо `DIR` укажите каталог с результатами соответствующего эксперимента. Для вывода используйте другой каталог.

| Команда | Что требуется помимо исходных CSV |
|---|---|
| `uv run --no-sync python -B -m submission.llm_stack --mode weights --source DIR` | Веса bge-m3, адаптеры Qwen и T-lite, TF-IDF и стек |
| `uv run --no-sync python -B -m submission.llm_stack --mode cached --source DIR` | Прогнозы нейросетей, TF-IDF и стек |
| `uv run --no-sync python -B -m submission.ruroberta_windows --source DIR` | Пять контрольных точек ruRoBERTa и метаданные |
| `uv run --no-sync python -B -m submission.lightgbm_stack --source DIR` | Параметры LightGBM и матрицы признаков либо прогнозы трёх энкодеров по фолдам |

### Калибровка и голосование

Для [сравнения методов](report.md#калибровка-вероятности-предложения) нужен архив прогнозов, который не входит в репозиторий. В примере CSV находятся в `../data/`, прогнозы в `../artifacts/`.

```bash
uv run --no-sync python -B -m experiments.calibrated --data ../data --source ../artifacts --repeat --qa bge --output artifacts/calibrated_bge
uv run --no-sync python -B -m experiments.choice --data ../data --source ../artifacts --jobs 4 --output artifacts/choice_verified
```

Обе команды используют прогнозы ruRoBERTa, bge-m3, Qwen2.5-7B и T-lite на `val` и `test`. Для Qwen2.5-7B нужны ответы двух запусков и оценки кандидатов. Для `experiments.choice` дополнительно требуются прогнозы mDeBERTa, оценки кандидатов от ruBERT-tiny2 и обученная модель TF-IDF.

Для языковых моделей, дообученных на объединении `train` и `val`, ответ собирается отдельно.

```bash
uv run --no-sync python -B -m experiments.refit --data ../data --source ../artifacts
```

Помимо прогнозов этого ансамбля нужны прогнозы оконной ruRoBERTa, оценки вероятности предложения и оценки отдельных кандидатов. Вариант исключён из сравнения, поскольку `val` использовалась при обучении.
