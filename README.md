# Quant Research — спринт 12

Оптимизатор портфеля, статистическая риск-модель и purged cross-validation.
Выполнены части 1–4; собес-блок отложен. Включены необходимые зависимости спринта 7.

## Запуск

Python 3.11–3.13, macOS/Linux, интернет при первой установке:

```bash
bash scripts/reproduce.sh
```

Команда устанавливает закреплённые зависимости, запускает тесты, получает
фиксированный архив данных, проверяет SHA-256 и заново строит все результаты.
Подробности, числа, графики и выводы — в [README спринта](sprints/s12/README.md).

## Структура

```text
quant-research/
├── pyproject.toml             # точные версии основных зависимостей
├── requirements.lock          # точные версии полного окружения
├── src/qr/
│   ├── optimizer.py           # cvxpy: alpha − risk − L1 turnover
│   ├── risk.py                # PCA + specific risk, EWMA volatility
│   ├── cv.py                  # purging + embargo
│   ├── backtest.py            # S07: альфы, комбинации, веса, P&L
│   └── data.py                # загрузка и проверка архива
├── tests/
│   ├── test_optimizer.py      # аналитика + SciPy
│   ├── test_risk.py           # sklearn PCA + EWMA + запрет future
│   ├── test_cv.py             # pandas intervals + sklearn KFold
│   └── test_backtest.py        # SciPy ranks + учёт NAV + причинность
├── scripts/
│   ├── reproduce.sh
│   ├── run_s12.py
│   ├── execute_notebooks.py   # выполнение ноутбуков с сохранением выводов
│   └── verify_outputs.py
├── data/                      # игнорируется Git, пересобирается скриптом
├── notes/
│   ├── research-12.md
│   ├── errors.md
│   └── interview-log.md       # отложено, 0 из 6 задач
└── sprints/
    ├── s07/README.md          # объём восстановленных зависимостей
    └── s12/
        ├── README.md
        ├── optimizer_backtest.ipynb
        ├── bias_test.ipynb
        ├── leakage_demo.ipynb
        ├── figures/
        └── results/           # таблицы, веса, аудит и метаданные
```

Исходный архив доступен публично в библиотеке Kenneth French; большие данные
хранятся в `data/`, а не в Git. Проверенный архив включён в локальный ZIP поставки
для удобства воспроизведения без повторного скачивания данных.

## Сдача

После проверки кода и результатов: создать репозиторий GitHub или добавить
remote существующего `quant-research`, закоммитить работу и отправить тег `s12`.
Ссылка для платформы: `https://github.com/<ник>/quant-research/tree/s12/sprints/s12`.
Собес-блок остаётся невыполненным, поэтому весь спринт автоматически не отмечен завершённым.
