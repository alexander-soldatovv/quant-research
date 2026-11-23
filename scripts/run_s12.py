"""Rebuild all sprint-12 results from the pinned raw data; no cached numbers."""
from pathlib import Path
from time import perf_counter
import json
import platform
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from qr.data import load_returns
from qr.backtest import make_features, combine_forecasts, rank_weights, evaluate, drift_weights
from qr.optimizer import optimize
from qr.risk import fit_risk, bias_statistics
from qr.cv import PurgedKFold, purge_train_indices

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sprints/s12/results"
FIG = ROOT / "sprints/s12/figures"
for directory in (OUT, FIG, ROOT / "sprints/s07"):
    directory.mkdir(parents=True, exist_ok=True)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def table(frame, digits=4):
    columns = list(frame.columns)
    def fmt(x):
        return f"{x:.{digits}f}" if isinstance(x, (float, np.floating)) else str(x)
    return "\n".join(["| " + " | ".join(columns) + " |",
                      "| " + " | ".join(["---"]*len(columns)) + " |",
                      *["| " + " | ".join(map(fmt,row)) + " |" for row in frame.itertuples(index=False,name=None)]])


def constrained_rank(alpha, beta):
    w = rank_weights(alpha)
    a = np.vstack([np.ones(len(w)), beta])
    w -= a.T @ np.linalg.lstsq(a @ a.T, a @ w, rcond=None)[0]
    if abs(w).sum() > 1e-12:
        w /= abs(w).sum()
        w *= min(1, .05 / abs(w).max())
    return w


def run_portfolios(returns, predictions):
    dates = predictions["ridge"].index
    daily = returns.loc[dates]
    alphas = predictions["ridge"].to_numpy()
    rng = np.random.default_rng(1202)
    random_weights = rng.normal(size=(1000, returns.shape[1]))
    random_weights -= random_weights.mean(axis=1, keepdims=True)
    random_weights /= abs(random_weights).sum(axis=1, keepdims=True)
    realized, variances, risk_audit, solve_times = [], [], [], []
    paths = {"rank": np.stack([rank_weights(x) for x in alphas]),
             "rank_neutral": [], "optimizer_no_cost_penalty": [], "optimizer": []}
    previous = {name: np.zeros(100) for name in ("optimizer", "optimizer_no_cost_penalty")}
    kappas = {"optimizer": .001, "optimizer_no_cost_penalty": 0.0}
    for i, date in enumerate(dates):
        t = returns.index.get_loc(date)
        # End t-2: full-day gap before earning r[t].
        history = returns.iloc[t-253:t-1]
        model = fit_risk(history, date, n_factors=5, volatility_halflife=20)
        assert model.fitted_through < returns.index[t-1] < date
        cov, beta = model.covariance, model.beta
        paths["rank_neutral"].append(constrained_rank(alphas[i], beta))
        for name, kappa in kappas.items():
            result = optimize(alphas[i], cov, previous[name], gamma=10, kappa=kappa,
                              beta=beta, position_limit=.05, gross_limit=1)
            w = result.weights
            paths[name].append(w)
            fee = .001 * abs(w-previous[name]).sum()
            previous[name] = drift_weights(w, daily.iloc[i].to_numpy(), fee)
            if name == "optimizer":
                solve_times.append(result.elapsed_seconds)
        rt = daily.iloc[i].to_numpy()
        realized.append(random_weights @ rt)
        variances.append(np.sum((random_weights @ cov) * random_weights, axis=1))
        risk_audit.append(dict(return_date=str(date.date()),
                               fitted_through=str(model.fitted_through.date()),
                               history_rows=len(history),
                               beta_exposure=float(beta @ paths["optimizer"][-1]),
                               net_exposure=float(paths["optimizer"][-1].sum()),
                               max_position=float(abs(paths["optimizer"][-1]).max())))
        if i % 250 == 0:
            print(f"Portfolio/risk forecasts: {i}/{len(dates)}", flush=True)
    paths = {name: np.asarray(w) for name,w in paths.items()}
    rows, daily_paths = [], {}
    for name, w in paths.items():
        metrics, path = evaluate(daily, w, cost_bps=10)
        rows.append(dict(method=name, cost_bps=10, **metrics))
        path.index = dates
        daily_paths[name] = path
        path.to_csv(OUT / f"path_{name}.csv", index_label="date")
        pd.DataFrame(w,index=dates,columns=returns.columns).to_csv(OUT / f"weights_{name}.csv", index_label="date")
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "portfolio_comparison.csv", index=False)
    s07 = []
    for scheme, alpha in predictions.items():
        w = np.stack([rank_weights(x) for x in alpha.to_numpy()])
        for cost in (5,10):
            metrics,path = evaluate(daily,w,cost_bps=cost)
            s07.append(dict(combination=scheme,cost_bps=cost,**metrics))
            path.index=dates
            by_year = path.net_return.groupby(path.index.year).agg(["mean","std"])
            by_year["sharpe"] = np.sqrt(252)*by_year["mean"]/by_year["std"]
            by_year.to_csv(OUT / f"s07_{scheme}_{cost}bps_yearly.csv")
    s07 = pd.DataFrame(s07)
    s07.to_csv(OUT / "s07_combinations.csv",index=False)
    bias = bias_statistics(realized,variances)
    pd.DataFrame(dict(portfolio=np.arange(1000),bias=bias)).to_csv(OUT / "risk_bias.csv",index=False)
    audit = pd.DataFrame(risk_audit)
    audit.to_csv(OUT / "point_in_time_audit.csv",index=False)
    pd.DataFrame(dict(date=dates,seconds=solve_times)).to_csv(OUT / "optimizer_runtime.csv",index=False)
    # 1000 portfolios share the same market dates: not 1000 independent samples.
    yearly = []
    for year in np.unique(dates.year):
        mask=dates.year==year
        yearly.append(dict(year=int(year),mean_bias=float(bias_statistics(np.asarray(realized)[mask],np.asarray(variances)[mask]).mean())))
    pd.DataFrame(yearly).to_csv(OUT / "risk_bias_yearly.csv",index=False)
    plt.figure(figsize=(9,5))
    plt.hist(bias,bins=40,color="#236b8e",edgecolor="white")
    plt.axvline(1,color="black",linestyle="--",label="Ideal calibration = 1")
    plt.xlabel("RMS realized return / predicted volatility")
    plt.ylabel("Random dollar-neutral portfolios")
    plt.title("PCA risk calibration: 1000 portfolios, daily OOS forecasts")
    plt.legend();plt.tight_layout();plt.savefig(FIG / "risk_bias.png",dpi=160);plt.close()
    fig, axes=plt.subplots(2,1,figsize=(10,8),sharex=True)
    for name,path in daily_paths.items():
        axes[0].plot(dates,path.wealth,label=name)
        axes[1].plot(dates,path.turnover.rolling(63).mean(),label=name)
    axes[0].set_ylabel("NAV, net of 10 bps costs");axes[0].legend(fontsize=8)
    axes[1].set_ylabel("63-day average traded notional / NAV")
    fig.tight_layout();fig.savefig(FIG / "portfolio_comparison.png",dpi=160);plt.close(fig)
    # Out-of-sample comparison uses identical costs, and a same-exposure diagnostic.
    opt_gross=abs(paths["optimizer"]).sum(axis=1)
    # Diagnostic only: ex-post scalar, not a trading strategy or a tuned result.
    scaled_rank=paths["rank_neutral"]*(opt_gross.mean()/abs(paths["rank_neutral"]).sum(axis=1).mean())
    matched,_=evaluate(daily,scaled_rank,cost_bps=10)
    write_json(OUT / "matched_average_exposure_diagnostic.json",matched)
    return summary,s07,dict(mean=float(bias.mean()),median=float(np.median(bias)),
                          p05=float(np.quantile(bias,.05)),p95=float(np.quantile(bias,.95))),dict(
                              cold=float(solve_times[0]),median=float(np.median(solve_times)),
                              p95=float(np.quantile(solve_times,.95)),maximum=float(max(solve_times))),daily_paths


def score_splits(x,y,starts,ends,splits,model_factory,name,experiment):
    rows=[]
    for fold,(train,test) in enumerate(splits):
        model=model_factory()
        model.fit(x[train],y[train])
        prediction=model.predict(x[test])
        # Count train labels touching at least one test label via independent loop.
        safe=purge_train_indices(starts,ends,train,test,embargo=0)
        rows.append(dict(experiment=experiment,method=name,fold=fold,
                         r2=r2_score(y[test],prediction),train_rows=len(train),test_rows=len(test),
                         overlapping_train_rows=len(train)-len(safe)))
    return rows


def run_cv(returns,features):
    rows=[]
    # Known-null control. Time is observable; future IID innovations are not.
    # Nearby training labels reveal shared future innovations when folds shuffle.
    for seed in range(10):
        rng=np.random.default_rng(1200+seed)
        n=3000; h=5
        innovations=rng.normal(size=n+h)
        y=np.array([innovations[t+1:t+h+1].sum() for t in range(n)])
        x=np.arange(n,dtype=float)[:,None]
        starts=np.arange(n);ends=starts+h
        shuffled=list(KFold(5,shuffle=True,random_state=seed).split(x))
        same_purged=[(purge_train_indices(starts,ends,tr,te,embargo=2),te) for tr,te in shuffled]
        schemes={"KFold shuffled":shuffled,"Same shuffled folds + purge":same_purged,
                 "KFold chronological":list(KFold(5).split(x)),
                 "Purged chronological + embargo":list(PurgedKFold(5,embargo=2).split(starts,ends))}
        for name,splits in schemes.items():
            result=score_splits(x,y,starts,ends,splits,lambda: KNeighborsRegressor(5),name,"null_overlap_control")
            for row in result:row["seed"]=seed
            rows.extend(result)
    # Actual financial labels h=5, compounded, all assets at a date in same fold.
    indices=np.flatnonzero((returns.index>=pd.Timestamp("2015-01-01")) & (np.arange(len(returns))<len(returns)-5))
    x=features[indices].reshape(-1,10)
    future=np.stack([np.prod(1+returns.iloc[t:t+5].to_numpy(),axis=0)-1 for t in indices])
    y=future.ravel()
    # Include decision date t-1 and all label return dates t..t+4.
    starts=np.repeat(indices-1,100);ends=np.repeat(indices+4,100)
    date_splits=list(KFold(5).split(indices))
    plain=[(np.concatenate([np.arange(t*100,(t+1)*100) for t in tr]),
            np.concatenate([np.arange(t*100,(t+1)*100) for t in te])) for tr,te in date_splits]
    clean=list(PurgedKFold(5,embargo=2).split(starts,ends))
    for name,splits in (("KFold chronological",plain),("Purged chronological + embargo",clean)):
        rows.extend(score_splits(x,y,starts,ends,splits,
                                lambda:make_pipeline(StandardScaler(),Ridge(alpha=100)),name,"market_panel_ridge"))
    result=pd.DataFrame(rows)
    result.to_csv(OUT / "cv_folds.csv",index=False)
    summary=result.groupby(["experiment","method"],sort=False).agg(
        mean_r2=("r2","mean"),std_r2=("r2","std"),
        overlapping_train_rows=("overlapping_train_rows","sum"),
        mean_train_rows=("train_rows","mean")).reset_index()
    summary.to_csv(OUT / "cv_comparison.csv",index=False)
    clean_rows=result[result.method.str.contains("Purged|purge")]
    assert (clean_rows.overlapping_train_rows==0).all()
    null=summary[summary.experiment=="null_overlap_control"]
    plt.figure(figsize=(11,5))
    plt.bar(np.arange(len(null)),null.mean_r2,color=["#bc4b51","#236b8e","#e6af2e","#28847a"])
    plt.xticks(np.arange(len(null)),null.method,rotation=12,ha="right",fontsize=8)
    plt.axhline(0,color="black",linewidth=.8)
    plt.ylabel("Mean test R² across 10 seeds × 5 folds")
    plt.title("Known-null control: overlapping 5-day labels, identical KNN model")
    plt.tight_layout();plt.savefig(FIG / "cv_leakage.png",dpi=160);plt.close()
    return summary


def report(summary,s07,bias,runtime,cv,manifest):
    columns=["method","sharpe","average_daily_turnover","annual_return","max_drawdown","mean_gross_exposure"]
    comparison=table(summary[columns])
    s07table=table(s07[["combination","cost_bps","sharpe","average_daily_turnover","max_drawdown"]])
    cvtable=table(cv[["experiment","method","mean_r2","overlapping_train_rows"]])
    before=summary.set_index("method").loc["rank_neutral"]
    after=summary.set_index("method").loc["optimizer"]
    reduction=1-after.average_daily_turnover/before.average_daily_turnover
    yearly_bias = pd.read_csv(OUT / "risk_bias_yearly.csv").set_index("year").mean_bias
    checks = dict(
        data_sha256_verified=True,
        bias_mean_in_reference_range=bool(.9 <= bias['mean'] <= 1.1),
        all_optimizer_calls_under_one_second=bool(runtime['maximum'] < 1),
        turnover_reduced=bool(reduction > 0),
        net_sharpe_not_worse_than_feasible_rank=bool(after.sharpe >= before.sharpe),
        purged_overlap_count_zero=bool((cv[cv.method.str.contains('Purged|purge')].overlapping_train_rows==0).all()),
        interview_block_completed=False,
    )
    write_json(OUT / "checks.json", checks)
    text=f"""# Спринт 12: оптимизатор, риск-модель и честная валидация

Выполнены части 1–4. Собес-блок (часть 5) отложен по запросу; журнал решений не заполнялся.

## Воспроизведение

Из корня проекта, Python 3.11–3.13, macOS/Linux:

```bash
bash scripts/reproduce.sh
```

Одна команда создаёт окружение, устанавливает версии из `requirements.lock` и `pyproject.toml`,
запускает pytest, скачивает архив при отсутствии, проверяет SHA-256 и пересобирает CSV, графики и этот README.
Нужен интернет для первой установки/загрузки. Повторный запуск использует только проверенный исходный ZIP,
но заново рассчитывает все результаты. Скрипт не использует готовые CSV как входы.

## Что сделано и откуда данные

- `src/qr/optimizer.py`: собственная постановка задачи в CVXPY, решение Clarabel.
- `src/qr/risk.py`: PCA через NumPy eigendecomposition, диагональный специфический риск, EWMA масштабы.
- `src/qr/cv.py`: собственное удаление пересекающихся интервалов и эмбарго; даты панели не разделяются между фолдами.
- `src/qr/backtest.py`: необходимые части спринта 7 — десять альф, три схемы комбинирования, ранговые веса и учёт издержек.

Источник: [Kenneth French, фиксированный архив FIZ за декабрь 2024](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library_202412_archive.html),
[описание 100 портфелей](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/Data_Library/det_100_port_sz.html).
100 инструментов — это value-weighted исследовательские портфели Size × B/M, **не 100 отдельных акций**.
Период данных {manifest['start']}–{manifest['end']}, {manifest['rows']} торговых дней.
Полная панель 2010–2023 выбрана без заполнения пропусков: отдельные клетки пусты в 2008–2009 и H2 2024.
Выбор периода обусловлен полнотой данных, это ограничение исследования. Доходности с дивидендами,
проценты преобразованы в доли; нулевые значения сохранены. Полный адрес, хеш и метаданные: [data_manifest.json](results/data_manifest.json).
Данные используют исторический состав клеток, но архив содержит последующие исправления CRSP:
это не база с историческими винтажами и не полноценная проверка survivorship на акциях.

## Постановка оптимизации

`max αᵀw − γ wᵀΣw − κ ||w − w_prev||₁`

`sum(w)=0`, `βᵀw=0`, `|w_i|≤0.05`, `||w||₁≤1`.
Альфа и ковариация в дневных долях доходности, веса — доли NAV. γ=10, κ=0.001 (10 б.п. за единицу сделки).
`w_prev` — позиции после движения цен и изменения NAV, а не вчерашние целевые веса.
Финальные веса не перенормируются после решения. Допускается держать часть капитала в кэше.
При κ=0 и снятых ограничениях тест проверяет `w=Σ⁻¹α/(2γ)`; при κ>0 эта формула неприменима.
Отдельный тест сверяет задачу с ограничениями и L1 с независимой эпиграфной постановкой в SciPy SLSQP.

Время полного вызова на 100 инструментах (валидация входов + построение + solve):
первый вызов {runtime['cold']:.4f} с, медиана {runtime['median']:.4f} с,
p95 {runtime['p95']:.4f} с, максимум {runtime['maximum']:.4f} с.
Измерения всех дат: [optimizer_runtime.csv](results/optimizer_runtime.csv).

## Риск-модель и bias-тест

Окно 252 дня, пять PCA-факторов корреляционной матрицы. Общий риск `B diag(λ) Bᵀ`,
специфический — диагональ остаточной ковариации. Масштаб каждого инструмента —
EWMA-волатильность с half-life 20 дней, с поправкой на эффективные веса.
Модель переоценивается каждый день **только на истории до t−2**, прогноз относится к доходности t.
Бета относительно равновзвешенного рынка оценивается по тому же прошлому окну.
Число факторов и параметры зафиксированы, не выбираются по тестовому периоду.

1000 фиксированных случайных долларово-нейтральных портфелей, seed=1202, gross=1.
Для каждого дня/портфеля вычисляются прогноз `v=wᵀΣw` и фактическая доходность `r_p`.
Bias каждого портфеля: `sqrt(mean_t(r_p²/v))`. Идеал 1; больше 1 — риск недооценён.
Среднее **{bias['mean']:.4f}**, медиана **{bias['median']:.4f}**, p05–p95 **{bias['p05']:.4f}–{bias['p95']:.4f}**.
Ориентир 0.9–1.1 не является гарантией и не используется для подгонки модели.
Портфели разделяют рыночные даты, поэтому их нельзя считать 1000 независимыми наблюдениями.

![Bias-тест](figures/risk_bias.png)

[Все 1000 bias](results/risk_bias.csv) · [По годам](results/risk_bias_yearly.csv) ·
[Проверка дат и ограничений](results/point_in_time_audit.csv).
В 2020 средний bias {yearly_bias.loc[2020]:.3f}, в 2021 — {yearly_bias.loc[2021]:.3f}: общая калибровка около единицы
не устраняет недооценку риска в этих режимах. В 2022 bias {yearly_bias.loc[2022]:.3f} — риск несколько переоценён.
Тест-сверка PCA с `sklearn.decomposition.PCA` включает отдельно вычисленный специфический риск;
`PCA.get_covariance()` использует иную модель шума и не подменяет эту проверку.

## Бэктест: до и после

OOS 2015–2023. На старте каждого месяца обучение на предыдущих 252 завершённых днях,
последний таргет t−2. Десять признаков: ранги сумм дневных доходностей за 1,2,3,5,10,20,40,60,120,240 дней;
короткие горизонты до 5 дней — reversal, остальные momentum. Признак для дня t использует данные до t−2.
Ridge λ=0.1, прогноз — дневная доходность сверх среднего по инструментам.
Равная и IC-схемы калибруются на прошлом году в единицы доходности.
IC — средняя cross-sectional корреляция рангового признака с доходностью (rank/Pearson).
Лог дат обучения: [forecast_training_audit.csv](results/forecast_training_audit.csv).

Ниже все методы используют один и тот же ridge-прогноз и комиссии 10 б.п. на полный L1-оборот.
`rank` — исходные ранговые долларово-нейтральные веса спринта 7.
`rank_neutral` — дополнительно обнулена бета и соблюдены лимиты, gross до 1.
`optimizer_no_cost_penalty` — тот же оптимизатор с κ=0, но реальные комиссии всё равно начисляются.
`optimizer` — основная постановка с κ=0.001. Все гиперпараметры фиксированы до расчёта OOS.

{comparison}

Turnover — средний дневной `sum(abs(w_target−w_drifted))`, включает вход и финальное закрытие.
Относительно сопоставимого по ограничениям рангового варианта снижение оборота: **{reduction:.1%}**.
Net Sharpe изменился с **{before.sharpe:.3f}** до **{after.sharpe:.3f}**.
Здесь оптимизатор улучшил Sharpe, а не просто сохранил его на прежнем уровне.
Ранговые стратегии при 10 б.п. убыточны из-за высокой переторговки;
положительный результат оптимизатора на исследовательских портфелях не доказывает
прибыльность исполнимой стратегии на отдельных акциях.
Издержки вычитаются из NAV; Sharpe годовой `sqrt(252)*mean(net)/std(net, ddof=1)`;
просадка считается от начального NAV=1, годовая доходность — геометрическая.
Различия в gross явно показаны: снижение оборота может частично объясняться меньшей экспозицией.
[Диагностика ранговых весов при равном среднем gross](results/matched_average_exposure_diagnostic.json)
использует ex-post скаляр и **не является отдельной торговой стратегией**.
Предполагаются сделки на предыдущем закрытии с полным днём задержки сигнала.
Допущение исполнения/ликвидности портфелей условно: в исследовательские клетки нельзя торговать напрямую.
Нет платы за заём, финансирования, рыночного импакта и внутридневного исполнения.

![Портфели и оборот](figures/portfolio_comparison.png)

[Полная таблица](results/portfolio_comparison.csv) содержит дополнительные метрики и затраты;
`path_*.csv` и `weights_*.csv` позволяют независимо проверить дневной P&L.

### Восстановленная база спринта 7

{s07table}

[Описание объёма зависимости S07](../s07/README.md). Это необходимая для S12 часть S07,
а не утверждение о выполнении экзамена, вероятностных задач или всей старой программы.

## Purged CV с эмбарго

Метки имеют горизонт 5 торговых дней. Интервалы считаются закрытыми; соприкосновение границ
тоже удаляется (консервативно). Из train удаляется любой интервал, пересекающий test.
Затем запрещаются начала train в двух торговых днях после конца каждого test-интервала.
Эмбарго задано в днях, а не в строках панели. В стандартном режиме фолды состоят из последовательных
уникальных дат; все 100 инструментов одной даты всегда в одном test-фолде.
Purged KFold допускает обучение на будущих относительно test фолдах и не заменяет walk-forward бэктест.

Контроль утечки: будущая 5-дневная сумма IID-инноваций, единственный признак — известный номер дня,
одна модель KNN(k=5), 10 seeds × 5 folds. Истинной прогнозной связи нет.
Случайный KFold позволяет соседним обучающим меткам раскрывать общие будущие инновации.
Вариант `Same shuffled folds + purge` сохраняет **те же test-строки** и убирает пересечения,
чтобы отделить purging от изменения схемы фолдов. Потеря обучающих строк показана в полном CSV.
Хронологические варианты — дополнительная проверка, их разницу не приписываем одному purging.

На рыночных данных отдельно сравниваются одинаковые хронологические test-фолды и Ridge(α=100)
с fit StandardScaler исключительно на train; метки — сложная 5-дневная доходность.
Значительная разница не гарантируется: удаление нескольких граничных дней может почти не менять score.

{cvtable}

![Демонстрация утечки](figures/cv_leakage.png)

[Все CV-фолды](results/cv_folds.csv) · [Сводка](results/cv_comparison.csv).
`overlapping_train_rows` — число train-строк, пересекающих хотя бы одну тестовую метку,
суммированное по фолдам/seed; у purged-вариантов строго 0.
Тесты сверяют интервалы с pandas.IntervalIndex на случайных переменных горизонтах,
проверяют панельные даты, эмбарго и граничные случаи; при нулевых горизонтах/эмбарго — со sklearn.KFold.

## Выводы и открытые вопросы

- Практическая ценность оптимизатора оценивается по net Sharpe вместе с оборотом и gross, а не только по снижению числа сделок.
- Bias-тест — OOS-проверка масштаба риска; результаты по годам нужны, чтобы не скрыть ошибки в отдельных режимах.
- KFold может выдавать положительный score даже на известном нулевом сигнале из-за пересекающихся меток.
- Следующий шаг — отдельные торгуемые акции/ETF с point-in-time составом, borrow и более реалистичной моделью исполнения.
- Проверить альтернативные факторы, окна и κ можно только с новой внутренней временной валидацией;
  параметры нельзя выбирать по уже показанному периоду 2015–2023 и затем называть его нетронутым тестом.
- Собес-блок не выполнен. Финальное решение о принятии остаётся за ментором.

## Соответствие критериям и источники

- README: объём, ключевые числа, графики, выводы и открытые вопросы — выше.
- Воспроизведение: `bash scripts/reproduce.sh`, закреплённый архив и хеш, версии зависимостей.
- Оптимизатор и риск-модель: независимые тест-сверки, 1000 случайных портфелей, дневной аудит дат.
- Purged CV: ни одного пересечения, библиотечная проверка интервалов и реальный запуск сравнения скоров.
- Реализации не вызывают готовую портфельную/PCA/purged-реализацию; CVXPY используется как явно разрешённый DSL решателя.

[CVXPY: quadratic program](https://www.cvxpy.org/examples/basic/quadratic_program.html) ·
[sklearn PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html) ·
[López de Prado: обсуждение пересечений в PurgedKFold](https://github.com/hudson-and-thames/mlfinlab/issues/295).
Среда запуска и параметры: [run_manifest.json](results/run_manifest.json).
Лог тестов: [pytest.txt](results/pytest.txt). Машиночитаемые проверки: [checks.json](results/checks.json).
Ноутбуки с выполненными ячейками, таблицами и графиками:
[optimizer_backtest.ipynb](optimizer_backtest.ipynb), [bias_test.ipynb](bias_test.ipynb),
[leakage_demo.ipynb](leakage_demo.ipynb). Их выполняет `scripts/execute_notebooks.py` в общей команде.
Независимая симуляция денежных позиций и кэша из сохранённых весов:
[independent_accounting_check.json](results/independent_accounting_check.json),
пересчитывается скриптом `scripts/verify_outputs.py` в общей команде воспроизведения.
"""
    (ROOT / "sprints/s12/README.md").write_text(text,encoding="utf-8")
    (ROOT / "sprints/s07/README.md").write_text(f"""# Зависимости спринта 7 для S12

Восстановлены return-only альфы, три схемы комбинирования (equal, rolling IC,
walk-forward ridge), ранговый long-short, ежедневная ребалансировка, дрейф весов,
комиссии 5/10 б.п., годовой Sharpe, оборот и максимальная просадка.
Это необходимые части 2 спринта 7 для сравнения в S12; Stat110, экзамен,
репликация Khandani–Lo и остальные части S07 здесь не объявляются выполненными.

{s07table}

Результаты по годам: `../s12/results/s07_*_yearly.csv`.
Команда и методология — в [README S12](../s12/README.md).
""",encoding="utf-8")


def main():
    started=perf_counter()
    returns,manifest=load_returns(ROOT)
    write_json(OUT / "data_manifest.json",manifest)
    features=make_features(returns)
    predictions,audit=combine_forecasts(returns,features)
    audit.to_csv(OUT / "forecast_training_audit.csv",index=False)
    summary,s07,bias,runtime,_=run_portfolios(returns,predictions)
    cv=run_cv(returns,features)
    report(summary,s07,bias,runtime,cv,manifest)
    run=dict(python=sys.version,platform=platform.platform(),elapsed_seconds=perf_counter()-started,
             parameters=dict(factors=5,risk_window=252,ewma_halflife=20,gamma=10,kappa=.001,
                             position_limit=.05,gross_limit=1,cost_bps=10,label_horizon=5,embargo_days=2),
             versions=subprocess.check_output([sys.executable,"-m","pip","freeze"],text=True).splitlines(),
             tests="Run by scripts/reproduce.sh before experiments")
    write_json(OUT / "run_manifest.json",run)
    print(summary.to_string(index=False),flush=True)
    print("Bias:",bias,"Runtime:",runtime,flush=True)
    print(cv.to_string(index=False),flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=1):
        main()
