"""Develop, freeze, then open a single registered holdout. Never tune on 2024."""
from argparse import ArgumentParser
from datetime import datetime, timezone
from hashlib import sha256
from pathlib import Path
import json
import platform
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from qr.backtest import evaluate
from qr.overfit import cscv, dsr, effective_trials, hac_mean_t, psr, sharpe
from qr.s14 import (URL, SHA256, START, DEV_END, HOLDOUT_START, HOLDOUT_END,
                   COST_BPS, load_panel, run_variants, variants)

ROOT = Path(__file__).resolve().parents[1]
SPRINT = ROOT / "sprints/s14"
RESULT = SPRINT / "results"
FIG = SPRINT / "figures"
CODE = ["src/qr/s14.py", "src/qr/overfit.py", "src/qr/backtest.py", "scripts/run_s14.py"]


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str) + "\n")


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def hashes():
    return {p: sha256((ROOT / p).read_bytes()).hexdigest() for p in CODE}


def development():
    configs = variants()
    returns = load_panel(ROOT)
    assert returns.index.max() < pd.Timestamp(HOLDOUT_START)
    dates, weights, audit = run_variants(returns, configs)
    panel, metrics = {}, []
    for c in configs:
        summary, path = evaluate(returns.loc[dates], weights[c["id"]], cost_bps=COST_BPS)
        panel[c["id"]] = path.net_return.to_numpy()
        metrics.append(dict(variant=c["id"], family=c["family"], **summary))
    panel = pd.DataFrame(panel, index=dates)
    summary = pd.DataFrame(metrics)
    RESULT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    panel.to_csv(RESULT / "development_returns.csv", index_label="date", float_format="%.15g")
    summary.to_csv(RESULT / "variant_metrics.csv", index=False)
    audit.to_csv(RESULT / "training_audit.csv", index=False)
    write(RESULT / "grid.json", configs)
    summaries = []
    for family in ("AL", "ML", "ALL"):
        columns = [c["id"] for c in configs if family == "ALL" or c["family"] == family]
        for blocks in (8, 10, 12):
            result, splits = cscv(panel[columns], blocks=blocks)
            splits["winner_id"] = [columns[i] for i in splits.winner]
            splits.to_csv(RESULT / f"cscv_{family}_{blocks}.csv", index=False)
            summaries.append(dict(family=family, variants=len(columns), **result))
            if blocks == 10:
                plt.figure(figsize=(7, 3.6))
                plt.hist(splits.logit, bins=20, color="#247d86", edgecolor="white")
                plt.axvline(0, color="#c54b43", ls="--")
                plt.xlabel("OOS rank logit (negative = below median)")
                plt.ylabel("Balanced splits")
                plt.title(f"{family}: PBO={result['pbo']:.1%}, {result['splits']} splits")
                plt.tight_layout()
                plt.savefig(FIG / f"pbo_{family}.png", dpi=160)
                plt.close()
    pd.DataFrame(summaries).to_csv(RESULT / "pbo_summary.csv", index=False)
    winner = summary.loc[summary.sharpe.idxmax(), "variant"]
    chosen = next(c for c in configs if c["id"] == winner)
    all_sr = sharpe(panel)
    eff = effective_trials(panel)
    rows = []
    for n in (1, 8, 16, 32, eff["estimate"]):
        rows.append(dict(variant=winner, **dsr(panel[winner], all_sr, n)))
    pd.DataFrame(rows).to_csv(RESULT / "dsr_sensitivity.csv", index=False)
    family_rows = []
    for family in ("AL", "ML"):
        family_metrics = summary[summary.family == family]
        best = family_metrics.loc[family_metrics.sharpe.idxmax(), "variant"]
        columns = family_metrics.variant.tolist()
        family_rows.append(dict(family=family, variant=best, **dsr(panel[best], sharpe(panel[columns]), 16)))
    pd.DataFrame(family_rows).to_csv(RESULT / "dsr_family.csv", index=False)
    evidence = dict(selected=chosen, development_start=str(dates[0].date()),
                    development_end=str(dates[-1].date()), observations=len(dates),
                    primary_dsr=rows[3], psr=psr(panel[winner]), effective_trials=eff,
                    hac_t_20=hac_mean_t(panel[winner]), acf1=float(panel[winner].autocorr()),
                    code_sha256=hashes(), dataset_sha256=SHA256,
                    selection="maximum net Sharpe over all 32 preregistered variants; no retuning")
    write(RESULT / "development.json", evidence)
    write(RESULT / "data_manifest.json", dict(url=URL, sha256=SHA256, instruments=returns.columns.tolist(),
          warmup_start=str(returns.index[0].date()), development_end=DEV_END, holdout=[HOLDOUT_START, HOLDOUT_END],
          vintage="2024-12 FIZ", units="decimal daily total return", missing_data="abort; no imputation",
          limitations="Research industry portfolios; retrospective CRSP revisions; not executable stock baskets"))
    pd.DataFrame(weights[winner], index=dates, columns=returns.columns).to_csv(RESULT / "development_weights.csv", index_label="date")
    _, path = evaluate(returns.loc[dates], weights[winner], cost_bps=COST_BPS)
    path.index = dates
    path.to_csv(RESULT / "development_path.csv", index_label="date")
    plt.figure(figsize=(9, 4))
    for family in ("AL", "ML"):
        subset = summary[summary.family == family]
        best = subset.loc[subset.sharpe.idxmax(), "variant"]
        plt.plot(dates, (1 + panel[best]).cumprod(), label=best)
    plt.ylabel("NAV after 10 bps one-way costs")
    plt.title("Development only: family winners, 2013-2023")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIG / "development_nav.png", dpi=160)
    plt.close()
    print(summary.sort_values("sharpe", ascending=False).to_string(index=False), flush=True)
    print(json.dumps(evidence, indent=2, ensure_ascii=False), flush=True)


def freeze():
    if (SPRINT / "spec.md").exists() or (RESULT / "holdout_receipt.json").exists():
        raise RuntimeError("An existing freeze must not be overwritten")
    dev = json.loads((RESULT / "development.json").read_text())
    if dev["code_sha256"] != hashes():
        raise RuntimeError("Code changed since development")
    spec = dict(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
                protocol="sprints/s14/protocol.md", **dev,
                holdout_start=HOLDOUT_START, holdout_end=HOLDOUT_END,
                cost_bps=COST_BPS, initial_holdout_position="cash",
                holdout_rule="Run only the selected variant; preserve outcome; no tuning")
    write(SPRINT / "spec.json", spec)
    (SPRINT / "spec.md").write_text(
        "# Замороженная спецификация спринта 14\n\n"
        f"Заморожено UTC: {spec['frozen_at_utc']}.\n\n"
        f"**Финальная стратегия: `{spec['selected']['id']}`.**\n\n"
        "Выбрана исключительно на 2013–2023 по максимальному net Sharpe из 32 вариантов.\n"
        "Протокол, сетка, исполнение, издержки и ограничения: [protocol.md](protocol.md).\n"
        "Точные параметры и хеши ниже и в [spec.json](spec.json).\n\n"
        "Холдаут: 2024-01-01–2024-12-31. Старт из кэша, один финалист.\n"
        "Результат не служит основанием для замены модели, параметров или периода.\n"
        "Для ML расписание ребалансов продолжается с 2013; если в начале холдаута\n"
        "ребаланс не назначен, до ближайшего ребаланса сохраняется кэш. Для AL\n"
        "состояние сигнала продолжается с прошлого, позиции открываются за комиссию.\n\n"
        "```json\n" + json.dumps(spec, indent=2, ensure_ascii=False) + "\n```\n", encoding="utf-8")
    print("Spec frozen. Commit spec.md, spec.json, protocol and code BEFORE holdout.")


def holdout(reproduce=False):
    spec_file = SPRINT / "spec.json"
    committed = git("show", "HEAD:sprints/s14/spec.json")
    spec = json.loads(committed)
    if json.loads(spec_file.read_text()) != spec or spec["code_sha256"] != hashes():
        raise RuntimeError("Frozen files do not match committed specification")
    freeze_commit = git("log", "-1", "--format=%H", "--", "sprints/s14/spec.md")
    out = ROOT / "data/reproduced_s14" if reproduce else RESULT
    out.mkdir(parents=True, exist_ok=True)
    receipt_file = out / "holdout_receipt.json"
    if receipt_file.exists() and not reproduce:
        raise RuntimeError("Holdout already opened. Only explicit reproduction is allowed.")
    receipt = dict(opened_at_utc=datetime.now(timezone.utc).isoformat(), freeze_commit=freeze_commit,
                   evaluated_commit=git("rev-parse", "HEAD"), selected=spec["selected"]["id"],
                   spec_sha256=sha256(spec_file.read_bytes()).hexdigest(), code_sha256=hashes(),
                   dataset_sha256=SHA256, mode="reproduction" if reproduce else "original evaluation")
    # Persist the opening BEFORE reading any holdout return. A failure stays visible.
    if reproduce:
        write(receipt_file, receipt)
    else:
        with receipt_file.open("x") as f:
            json.dump(receipt, f, indent=2)
    returns = load_panel(ROOT, end=HOLDOUT_END)
    dates, weights, audit = run_variants(returns, [spec["selected"]], reset_date=HOLDOUT_START)
    mask = dates >= pd.Timestamp(HOLDOUT_START)
    holdout_dates = dates[mask]
    w = weights[spec["selected"]["id"]][mask]
    metrics, path = evaluate(returns.loc[holdout_dates], w, cost_bps=COST_BPS)
    path.index = holdout_dates
    path.to_csv(out / "holdout_path.csv", index_label="date")
    pd.DataFrame(w, index=holdout_dates, columns=returns.columns).to_csv(out / "holdout_weights.csv", index_label="date")
    audit.to_csv(out / "holdout_training_audit.csv", index=False)
    details = dict(selected=spec["selected"], start=str(holdout_dates[0].date()),
                   end=str(holdout_dates[-1].date()), observations=len(path), metrics=metrics,
                   psr=psr(path.net_return), hac_t_20=hac_mean_t(path.net_return),
                   acf1=float(path.net_return.autocorr()), freeze_commit=freeze_commit,
                   holdout_total_return=float(path.wealth.iloc[-1] - 1),
                   holdout_gross_total_return=float(np.prod(1 + path.gross_return) - 1))
    write(out / "holdout.json", details)
    if reproduce:
        original = pd.read_csv(RESULT / "holdout_path.csv")
        rebuilt = pd.read_csv(out / "holdout_path.csv")
        np.testing.assert_allclose(original.select_dtypes("number"), rebuilt.select_dtypes("number"), atol=1e-12, rtol=1e-10)
        print("Fixed-protocol reproduction matches original holdout; no reselection on holdout.")
    else:
        fig, ax = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        ax[0].plot(path.index, path.wealth, color="#247d86")
        ax[0].axhline(1, color="gray", ls="--")
        ax[0].set_ylabel("Net NAV")
        ax[0].set_title(f"Single frozen holdout: {spec['selected']['id']}, 2024")
        wealth = np.r_[1., path.wealth.to_numpy()]
        drawdown = wealth / np.maximum.accumulate(wealth) - 1
        ax[1].fill_between(path.index, drawdown[1:], 0, color="#c54b43", alpha=.6)
        ax[1].set_ylabel("Drawdown")
        fig.tight_layout()
        fig.savefig(FIG / "holdout.png", dpi=160)
        plt.close(fig)
    print(json.dumps(details, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("stage", choices=["develop", "freeze", "holdout"])
    parser.add_argument("--reproduce", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.stage == "develop":
            development()
        elif args.stage == "freeze":
            freeze()
        else:
            holdout(args.reproduce)
