"""Independent dollar-holdings accounting and integrity of delivered outputs."""
from pathlib import Path
import json
import re

import numpy as np
import pandas as pd
import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "sprints/s12/results"


def main():
    for name in ("optimizer_backtest.ipynb", "bias_test.ipynb", "leakage_demo.ipynb"):
        notebook = nbformat.read(ROOT / "sprints/s12" / name, as_version=4)
        nbformat.validate(notebook)
        cells = [cell for cell in notebook.cells if cell.cell_type == "code"]
        assert cells and all(cell.execution_count is not None for cell in cells)
        assert all(o.output_type != "error" for cell in cells for o in cell.outputs)
        assert any("image/png" in o.get("data", {}) for cell in cells for o in cell.outputs)
    returns = pd.read_csv(ROOT / "data/processed/returns.csv",index_col=0,parse_dates=True)
    summary = pd.read_csv(OUT / "portfolio_comparison.csv")
    results = []
    for method in summary.method:
        weights = pd.read_csv(OUT / f"weights_{method}.csv",index_col=0,parse_dates=True)
        saved = pd.read_csv(OUT / f"path_{method}.csv",index_col=0,parse_dates=True)
        nav, cash = 1., 1.
        holdings = np.zeros(weights.shape[1])
        nav_path = []
        for j,(date,row) in enumerate(weights.iterrows()):
            target = row.to_numpy()*nav
            trades = target-holdings
            cash -= trades.sum()+.001*abs(trades).sum()
            holdings = target*(1+returns.loc[date].to_numpy())
            if j == len(weights)-1:
                cash += holdings.sum()-.001*abs(holdings).sum()
                holdings *= 0
            nav = cash+holdings.sum()
            nav_path.append(nav)
        error = float(np.max(abs(np.asarray(nav_path)-saved.wealth.to_numpy())))
        assert error < 1e-10, (method,error)
        results.append(dict(method=method,max_nav_error=error))
    audit = pd.read_csv(OUT / "point_in_time_audit.csv")
    assert (pd.to_datetime(audit.fitted_through)<pd.to_datetime(audit.return_date)).all()
    assert audit.beta_exposure.abs().max()<1e-7
    assert audit.net_exposure.abs().max()<1e-7
    assert audit.max_position.max()<=.0500001
    cv = pd.read_csv(OUT / "cv_folds.csv")
    assert (cv[cv.method.str.contains("Purged|purge")].overlapping_train_rows==0).all()
    (OUT / "independent_accounting_check.json").write_text(json.dumps(results,indent=2))
    for path in ROOT.rglob("*.md"):
        if ".venv" in path.parts:
            continue
        for link in re.findall(r"\]\(([^)]+)\)",path.read_text()):
            if not link.startswith(("http:","https:","#")):
                assert (path.parent/link).exists(), (path,link)
    print("Verified saved NAV against independent dollar-holdings/cash simulation.")
    print("Verified dates, portfolio constraints, zero purged overlaps and local Markdown links.")


if __name__ == "__main__":
    main()
