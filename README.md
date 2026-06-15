# Реализация SASRec и Bert4Rec на PyTorch

Проект содержит две последовательные рекомендательные модели, реализованные на
чистом PyTorch:

- `SASRec`: каузальный Transformer для предсказания следующего объекта.
- `Bert4Rec`: двунаправленный Transformer без каузальной маски, обучаемый как
  masked language model с токеном `[MASK]`.

В проекте также реализован единый бенчмарк для сравнения стратегий негативного
сэмплирования и функций потерь на одинаковом разбиении данных.

## Что реализовано

- Ручная реализация multi-head attention и Transformer-блока без
  `nn.TransformerEncoder`.
- Единый тренировочный цикл для `SASRec`, `Bert4Rec` и всех конфигураций
  бенчмарка.
- Подготовка последовательностей с leave-one-out разбиением.
- Left-padding последовательностей для батчевой обработки.
- Каузальная задача для `SASRec` и masked-LM задача для `Bert4Rec`.
- Негативное сэмплирование:
  - `uniform`;
  - `popularity`;
  - `in-batch`.
- Функции потерь:
  - `bce`;
  - `bpr`;
  - `sampled_softmax`;
  - `full_softmax`.
- Метрики ранжирования:
  - `HR@k`;
  - `NDCG@k`;
  - `MRR`.
- Оценка на одном отложенном объекте и 100 сэмплированных негативных
  кандидатах.
- Скрипт для запуска сетки экспериментов по стратегиям негативов и функциям
  потерь.

## Установка

Нужен Python 3.12. Зависимости устанавливаются через `uv`.

```bash
make venv
make install
```

Устройство выбирается автоматически через `train.device: auto`: CUDA, Apple MPS
или CPU.

## Быстрый запуск

```bash
make test
make data
make smoke
```

Полное обучение моделей:

```bash
.venv/bin/python -m recsys.train --config configs/sasrec_ml1m.yaml
.venv/bin/python -m recsys.train --config configs/bert4rec_ml1m.yaml
```

Запуск бенчмарка негативов и функций потерь:

```bash
.venv/bin/python experiments/run_benchmark.py --config configs/benchmark.yaml
```

Режим `--smoke` запускает короткую проверку всего пайплайна. Режим
`--render-only` пересобирает страницу бенчмарка из сохраненных
`results/*.json` без повторного обучения.

## Структура проекта

```text
src/recsys/
  data/
    download.py    загрузка и препроцессинг ML-1M / Amazon Beauty
    dataset.py     leave-one-out split, padding, каузальная и masked задачи
    negatives.py   UniformSampler, PopularitySampler, InBatchSampler
  models/
    layers.py      multi-head attention и TransformerBlock
    sasrec.py      каузальная модель SASRec
    bert4rec.py    двунаправленная masked-LM модель Bert4Rec
  losses.py        BCE, BPR, sampled softmax, full softmax
  metrics.py       HR@k, NDCG@k, MRR
  eval.py          оценка на 100 сэмплированных негативах
  train.py         общий тренировочный цикл по YAML-конфигу
experiments/
  run_benchmark.py запуск сетки 3x3 и запись results/ + docs/benchmarks.md
configs/
  sasrec_ml1m.yaml
  bert4rec_ml1m.yaml
  sasrec_beauty.yaml
  benchmark.yaml
tests/
  unit-тесты для моделей, метрик, негативов и функций потерь
```

## Основные решения реализации

- Модель возвращает скрытое состояние последовательности, сэмплер формирует
  негативные кандидаты, функция потерь превращает scores в скаляр. Поэтому
  модель, сэмплер и loss можно менять независимо через конфиг.
- Для предсказания используется одна позиция: последний релевантный столбец
  последовательности.
- `SASRec` читает последний реальный item, а `Bert4Rec` добавляет `[MASK]` и
  читает его позицию.
- Обе модели используют общий интерфейс `model.predict(tokens, candidates)`.
- Выходные scores используют ту же таблицу item-embedding, что и входные
  представления.
- Padding embedding фиксируется нулем, а полностью замаскированные строки
  attention обрабатываются через `nan_to_num`.
- Негативные кандидаты для оценки сэмплируются один раз с фиксированным seed,
  чтобы разные конфигурации сравнивались на одинаковых кандидатах.

## Данные и конфиги

Основной датасет для воспроизведения экспериментов: MovieLens-1M. Для Amazon
Beauty в проекте есть загрузчик и конфиг `configs/sasrec_beauty.yaml`.

YAML-конфиги управляют:

- моделью;
- размерностями Transformer-блока;
- длиной последовательности;
- batch size;
- количеством эпох;
- устройством;
- стратегией негативного сэмплирования;
- функцией потерь;
- параметрами оценки.

## Тесты

```bash
make test
```

Тесты проверяют:

- корректность формул метрик на ручных примерах;
- исключение positive item из негативов;
- учет частот в popularity sampler;
- отсутствие утечки будущего через каузальную маску `SASRec`;
- двунаправленность `Bert4Rec`;
- корректную разметку masked-позиций;
- то, что функции потерь предпочитают более высокий score для positive item.
