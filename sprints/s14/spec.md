# Замороженная спецификация спринта 14

Заморожено UTC: 2026-12-03T14:28:50.869054+00:00.

**Финальная стратегия: `ML_l1_t504_r21`.**

Выбрана исключительно на 2013–2023 по максимальному net Sharpe из 32 вариантов.
Протокол, сетка, исполнение, издержки и ограничения: [protocol.md](protocol.md).
Точные параметры и хеши ниже и в [spec.json](spec.json).

Холдаут: 2024-01-01–2024-12-31. Старт из кэша, один финалист.
Результат не служит основанием для замены модели, параметров или периода.
Для ML расписание ребалансов продолжается с 2013; если в начале холдаута
ребаланс не назначен, до ближайшего ребаланса сохраняется кэш. Для AL
состояние сигнала продолжается с прошлого, позиции открываются за комиссию.

```json
{
  "frozen_at_utc": "2026-12-03T14:28:50.869054+00:00",
  "protocol": "sprints/s14/protocol.md",
  "selected": {
    "id": "ML_l1_t504_r21",
    "family": "ML",
    "ridge": 1.0,
    "train": 504,
    "rebalance": 21
  },
  "development_start": "2013-01-02",
  "development_end": "2023-12-29",
  "observations": 2768,
  "primary_dsr": {
    "variant": "ML_l1_t504_r21",
    "value": 8.598497469591848e-10,
    "z": -6.022286673214908,
    "daily_sharpe": 0.014036178584971496,
    "benchmark_daily": 0.12898899275228035,
    "observations": 2768,
    "skew": -0.5590651266372494,
    "kurtosis": 7.166483350402609,
    "independent_trials": 32.0,
    "trial_sharpe_std": 0.06142718510221268
  },
  "psr": {
    "value": 0.768935068113908,
    "z": 0.7353442527479904,
    "daily_sharpe": 0.014036178584971496,
    "benchmark_daily": 0.0,
    "observations": 2768,
    "skew": -0.5590651266372494,
    "kurtosis": 7.166483350402609
  },
  "effective_trials": {
    "mean_correlation": 0.2645722331964222,
    "estimate": 23.79826077091091
  },
  "hac_t_20": 0.8377286381631638,
  "acf1": 0.052967797905502254,
  "code_sha256": {
    "src/qr/s14.py": "0461a74d43e09cf796a96bb8077ed968f18f19f94eaf0feca92c76bcf9686ab1",
    "src/qr/overfit.py": "6d87fb7a02d6fdac34101c40e16d9ff9f80aaf38140ed0eb7a235e0dacf49639",
    "src/qr/backtest.py": "83b81e16b3d9971e3ba09ddababf7bfb31ddf97e648bc1d168c577eb71945645",
    "scripts/run_s14.py": "ff8f8247a635b80b3abf9f9a05116fb4d6662bd4a80861fde080d115989a2c37"
  },
  "dataset_sha256": "baf937f37987aef19b8e86b550337e435d565646fe57c28b76f459c1266d7d2e",
  "selection": "maximum net Sharpe over all 32 preregistered variants; no retuning",
  "holdout_start": "2024-01-01",
  "holdout_end": "2024-12-31",
  "cost_bps": 10,
  "initial_holdout_position": "cash",
  "holdout_rule": "Run only the selected variant; preserve outcome; no tuning"
}
```
