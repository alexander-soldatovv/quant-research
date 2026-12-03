"""Independent self-financing cash-and-holdings reconciliation."""
from pathlib import Path
import json

import numpy as np
import pandas as pd

from qr.s14 import load_panel, DEV_END, HOLDOUT_END

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sprints/s14/results"


def reconcile(period):
    w = pd.read_csv(OUT / f"{period}_weights.csv", index_col=0, parse_dates=True)
    saved = pd.read_csv(OUT / f"{period}_path.csv", index_col=0, parse_dates=True)
    r = load_panel(ROOT, end=HOLDOUT_END if period == "holdout" else DEV_END).loc[w.index, w.columns]
    holdings = np.zeros(w.shape[1])
    cash, nav = 1.0, 1.0
    rows = []
    for i, (rt, wt) in enumerate(zip(r.to_numpy(), w.to_numpy())):
        opening = nav
        target = wt * opening
        trades = target - holdings
        fee = .001 * abs(trades).sum()
        cash -= trades.sum() + fee
        holdings = target * (1 + rt)
        traded = abs(trades).sum()
        if i == len(r) - 1:
            closing = abs(holdings).sum()
            fee += .001 * closing
            traded += closing
            cash += holdings.sum() - .001 * closing
            holdings[:] = 0
        nav = cash + holdings.sum()
        rows.append((nav / opening - 1, nav, fee / opening, traded / opening))
    independent = np.asarray(rows)
    reference = saved[["net_return", "wealth", "cost", "turnover"]].to_numpy()
    np.testing.assert_allclose(independent, reference, atol=1e-12, rtol=1e-10)
    return dict(rows=len(w), max_abs_error=float(abs(independent - reference).max()),
                max_actual_gross=float(w.abs().sum(axis=1).max()),
                max_actual_position=float(w.abs().max().max()),
                max_abs_actual_net=float(w.sum(axis=1).abs().max()), passed=True)


if __name__ == "__main__":
    result = {"development": reconcile("development")}
    if (OUT / "holdout.json").exists():
        result["holdout"] = reconcile("holdout")
    (OUT / "independent_accounting.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
