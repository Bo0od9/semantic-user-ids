# Семантические идентификаторы пользователей для решения задачи рекомендации

Код к выпускной квалификационной работе.

## Структура репозитория

| Каталог | Назначение |
|---|---|
| `src/` | основной код (модели, обучение, метрики) |
| `scripts/` | точки входа: запуск, сведение результатов, статистика |
| `configs/` | конфигурации Hydra |
| `research/` | прототипы методов построения кодов (rkmeans, hskmeans, tiger, mi_proto, whitened RQ-VAE) |
| `tests/` | pytest |
| `results/` | результаты прогонов: метрики, статистика |
| `runs/` | сырые журналы прогонов (конфиги Hydra, логи обучения) |

**Соглашение по скриптам.** Для эксперимента обычно есть тройка:
`train_*` / `run_*` — запуск, `aggregate_*` — сводка по сидам,
`stats_*` — проверка значимости. Часть скриптов `scripts/` относится к
исследовательскому процессу (прогоны спринтов/блоков, журнал запусков) и не
привязана напрямую к финальным экспериментам диплома.

## Запуск

```bash
uv sync                                   # установка зависимостей
uv run python scripts/train_sasrec.py     # пример запуска
uv run pytest                             # тесты
```

Порядок пайплайна: подготовка данных -> SASRec -> (PCA / RQ-VAE / HSK-Means / …)
-> прикладные эксперименты.

## Артефакты экспериментов

Репозиторий включает результаты проведённых прогонов:

- `results/` — CSV-таблицы: метрики качества прогонов, статистика значимости
  (`stats_*.csv` — p-value, доверительные интервалы, размер эффекта) и итоговые
  вердикты по гипотезам (`*_decisions.csv` — `PASS`/`NEGATIVE`). Ключевые
  эксперименты прогоняются с сидами 42/43/44 и усредняются. Скрипты
  `aggregate_*` сводят метрики по сидам, `stats_*` считают значимость.
- `runs/` — сырые журналы прогонов: `logs/` (логи обучения), `hydra_outputs/`
  и `hydra_multirun/` (конфиги и логи Hydra).

---

# Раздел 1. Построение семантических идентификаторов

## 1.1 Данные и базовые модели

- **Подготовка датасета Yambda:** `scripts/01_load_and_inspect.py` …
  `scripts/09_build_item_id_map.py` — последовательный нумерованный пайплайн
  (фильтрация, дедупликация, временной сплит, подвыборки).
- **Загрузка данных:** `src/data/` — `dataset.py` (выборки, таргеты),
  `paths.py` (пути к артефактам).
- **SASRec-ID и SASRec-Content:** `src/sasrec/` — `model.py`, `trainer.py`,
  `loss.py`, `dataset.py`, `collate.py`, `eval_loop.py`; `extract.py` —
  извлечение пользовательских векторов `z_u`.
- **Простые базовые модели:** `src/baselines/` (`random_rec.py`,
  `popularity.py`); `src/pca/model.py` — PCA-сжатие `z_u`.
- **Запуск:** `scripts/train_sasrec.py`, `tune_sasrec.py` (подбор
  гиперпараметров), `finetune_sasrec_id.py`, `train_random.py`,
  `train_mostpop.py`, `train_pca.py`, `extract_user_vectors.py`. Сводки —
  `aggregate_sasrec.py`, `aggregate_baselines.py`, `aggregate_pooling_comparison.py`
  (выбор mean/last pooling).
- **Конфиги:** `configs/sasrec_id.yaml`, `sasrec_content.yaml`,
  `tune_sasrec.yaml`, `random.yaml`, `mostpop.yaml`, `pca.yaml`.

## 1.2 Методика проверки кодов

- **Метрики:** `src/metrics/` — `metrics.py`, `ranking.py`, `tail_diversity.py`.
- **Диагностический поиск по группам/префиксам:**
  `src/retrieval/group_retrieval.py`, `src/retrieval/leave_one_out.py`.
- **Запуск:** `scripts/run_retrieval_2_3_to_2_5.py`, `eval_user_vectors.py`,
  `eval_rqvae_run.py`.

## 1.3 RQ-VAE и не только

- **RQ-VAE:** `src/rqvae/` — `model.py`, `codebook.py`,
  `loss.py`, `trainer.py`, `dataset.py`, `collate.py`, `extract.py`,
  `analysis.py` (метрики реконструкции и префиксов). Совместный вариант —
  `joint_model.py`, `joint_trainer.py`, `model_with_encoder.py`,
  `trainer_with_encoder.py`.
- **Запуск:** `scripts/train_rqvae.py`, `train_rqvae_joint.py`,
  `eval_rqvae_run.py`, `aggregate_rqvae.py`, `prepare_residual_vectors.py`.
  Конфиги — `configs/rqvae*.yaml`.
- **Residual k-means:** `research/rkmeans/`.
- **RQ-VAE с ZCA-whitening:** `research/semantic_ids/`.
- **TIGER-like (обучаемое пространство):** `research/tiger/`.

## 1.4 Иерархические коды HSK-Means

`research/hskmeans/` — `model.py` (сферический иерархический k-means),
`trainer.py`, `extract.py`, `analysis.py`; в подкаталоге
`research/hskmeans/scripts/`: `train_hskmeans.py`, `eval_hskmeans.py`,
`run_neighbor_popularity.py`, `run_adaptive_prefix.py`,
`visualize_hskmeans.py`; конфиги — в `research/hskmeans/configs/`.

## 1.5 MI-PROTO: коды нескольких интересов

`research/mi_proto/` — `model.py`, `trainer.py`, `extract.py`; в подкаталоге
`research/mi_proto/scripts/`: `build_mi_proto.py`, `eval_mi_proto_retrieval.py`.

---

# Раздел 2. Встраивание семантических идентификаторов в рекомендательные системы

## 2.1 Прямая интеграция в SASRec-ID

- **Объединение представлений:** `src/fusion/` — `model.py` (FusionModel:
  residual-add / FiLM / gated), `code_source.py` (обучаемые и фиксированные
  таблицы эмбеддингов `E_d`, вектор `$\phi(c_u)$`), `trainer.py`, `dataset.py`,
  `collate.py`, `eval_loop.py`, `extract.py`. Совместное дообучение опирается на
  `src/rqvae/joint_*`.
- **Запуск:** `scripts/train_fusion.py`. Сводки и значимость —
  `aggregate_fusion.py`, `aggregate_fusion_hskmeans.py`, `stats_fusion.py`,
  `stats_fusion_modes.py`, `stats_fusion_wd_fix.py`, `report_stage_3_1.py`.
- **Конфиги:** `configs/fusion_3_1*.yaml` (объединение представлений; `_film`,
  `_gated` — механизмы; `_pca`, `_hskmeans`, `_tiger_tuned` — источники кода),
  `configs/fusion_3_2*.yaml` (совместное дообучение).

## 2.2 Семантические коды как признаки совместимости

- **Признак совместимости:** `src/semantic_stats/compatibility.py`,
  `loo_counts.py` (leave-one-out счётчики); таблицы —
  `scripts/build_compatibility_tables.py`.
- **Объектные и префиксные коды:** `src/semantic_ids/` — `item_codes.py`,
  `prefix_tokens.py`, `graph_codes.py`; построение —
  `scripts/build_item_semantic_codes.py`, `build_flat_user_codes.py`.
- **Переранжировщик CatBoost:** `src/catboost_ranker/` — `features.py`
  (признаки), `interactions.py`, `dataset.py`, `trainer.py`, `eval_loop.py`.
- **Запуск:** `scripts/run_compatibility_diagnostics.py`,
  `train_compat_reranker.py`, `compute_compat_feature_importance.py`. Сводки и
  значимость — `aggregate_compat_reranker.py`, `stats_compat_reranker.py`.

## 2.3 Переранжирование поверх SASRec

- **Оценка SASRec как признак:** `src/catboost_ranker/sasrec_scores.py`,
  `src/retrieval/sasrec_scorer.py`.
- **Запуск:** `scripts/train_sasrec_compat_reranker.py`,
  `aggregate_sasrec_compat_reranker.py`, `stats_sasrec_compat_reranker.py`.

## 2.4 Переранжирование на сложных отрицательных примерах

- **Listwise-обучение CatBoost:** `src/catboost_ranker/listwise_dataset.py`,
  `listwise_trainer.py`, `listwise_eval.py`; пул hard negatives —
  `src/retrieval/hard_negatives.py`.
- **Запуск:** `scripts/train_hard_negative_catboost_reranker.py`,
  `aggregate_hard_negative_catboost.py`, `stats_hard_negative_catboost.py`,
  `stats_hard_negative_catboost_excl_all_pos.py`.

## 2.5 Генерация кандидатов

- **Генераторы:** `src/retrieval/` — `candidates_lib.py`, `compat_candidates.py`
  (по совместимости), `hybrid_candidates.py` (гибрид), `group_retrieval.py`.
- **Запуск:** `scripts/run_candidate_generation.py`,
  `run_hybrid_candidate_generation.py`. Сводки и значимость —
  `aggregate_candidate_generation.py`, `aggregate_hybrid_candidate_generation.py`,
  `stats_candidate_generation.py`, `stats_hybrid_candidate_generation.py`.

## 2.6 Ансамблирование оценок

- **Запуск:** `scripts/run_score_ensemble.py`. Сводки —
  `aggregate_score_ensemble.py`, `aggregate_adaptive_prefix.py` (адаптивная
  глубина префикса). Значимость — `stats_score_ensemble.py`,
  `stats_score_ensemble_revalidated.py`.
- **Контроль случайного хеширования:** `src/utils/random_hash_codes.py`.
  Префиксный словарь — `scripts/build_prefix_vocab.py`.

## 2.7 Структурные свойства кодов

- **HSK vs flat:** `src/quantization/flat.py`,
  `scripts/build_flat_user_codes.py`.
- **CodeOnlyMF (вклад структуры кода):** `src/codemf/` — `model.py`,
  `trainer.py`, `dataset.py`, `collate.py`, `eval_loop.py`; запуск —
  `scripts/train_codemf.py`, `aggregate_codemf.py`; конфиги — `configs/codemf_*.yaml`.
- **PQ vs random hash, ёмкость кода:**
  `scripts/stats_pq_capacity_sweep.py`, `run_retrieval_K_ablation.py`,
  `aggregate_d4_capacity_sweep.py`, `stats_d4_capacity_sweep.py`,
  `build_code_budget_diagnostics.py`.
- **Глубина префикса (HSK-retrieval):** `scripts/run_short_prefix_retrieval.py`,
  `build_short_prefix_vectors.py`, `aggregate_short_prefix.py`,
  `run_weighted_multi_level_prefix.py`, `aggregate_hsk_retrieval.py`,
  `stats_hsk_retrieval.py`.

---

## Общая инфраструктура

- `src/stats/` — статистика: `multitest.py` (поправка Холма), `paired.py`
  (парные тесты).
- `src/utils/` — `aggregator.py` (сведение метрик по сидам), `manifest.py`
  (журнал прогонов), `seed.py`, `io.py`.
- `src/semantic_stats/segments.py` — сегментный анализ.
- `src/logger/wandb_writer.py` — логирование в W&B.
