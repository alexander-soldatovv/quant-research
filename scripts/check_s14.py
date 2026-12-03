"""Check deliverable integrity and distinguish completed work from user actions."""
from hashlib import sha256
from pathlib import Path
import json
import re
import subprocess

import nbformat
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SPRINT = ROOT / "sprints/s14"
OUT = SPRINT / "results"


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


grid = json.loads((OUT / "grid.json").read_text())
spec = json.loads((SPRINT / "spec.json").read_text())
hold = json.loads((OUT / "holdout.json").read_text())
receipt = json.loads((OUT / "holdout_receipt.json").read_text())
dev = json.loads((OUT / "development.json").read_text())
notebook = nbformat.read(SPRINT / "research.ipynb", as_version=4)
nbformat.validate(notebook)
freeze = receipt["freeze_commit"]
frozen_matches = json.loads(git("show", f"{freeze}:sprints/s14/spec.json")) == spec
holdout_not_in_freeze = subprocess.run(["git", "cat-file", "-e", f"{freeze}:sprints/s14/results/holdout.json"], cwd=ROOT, capture_output=True).returncode != 0
checks = dict(
    all_32_trials_preserved=len(grid) == 32 and len(pd.read_csv(OUT / "variant_metrics.csv")) == 32,
    at_least_16_each_family=all(sum(c["family"] == family for c in grid) >= 16 for family in ("AL", "ML")),
    development_excludes_holdout=dev["development_end"] < spec["holdout_start"],
    freeze_committed_before_holdout=frozen_matches and holdout_not_in_freeze,
    frozen_code_unchanged=all(sha256((ROOT / p).read_bytes()).hexdigest() == value for p, value in spec["code_sha256"].items()),
    receipt_matches_spec=sha256((SPRINT / "spec.json").read_bytes()).hexdigest() == receipt["spec_sha256"],
    only_one_frozen_holdout_variant=hold["selected"] == spec["selected"] and receipt["selected"] == spec["selected"]["id"],
    notebook_executed_without_errors=all(cell.execution_count is not None and all(o.output_type != "error" for o in cell.outputs) for cell in notebook.cells if cell.cell_type == "code"),
    pdf_is_four_pages=len(re.findall(rb"/Type\s*/Page\b", (SPRINT / "research_report.pdf").read_bytes())) == 4,
    ten_written_answers=len(re.findall(r"^## \d+\.", (SPRINT / "questions_answers.md").read_text(), re.M)) == 10,
    both_defense_versions_exist=all((SPRINT / f"defense_{n}min.md").exists() for n in (3, 15)),
    independent_accounting_passed=all(v["passed"] for v in json.loads((OUT / "independent_accounting.json").read_text()).values()),
    pytest_passed="35 passed" in (OUT / "pytest.txt").read_text(),
)
assert all(checks.values()), checks
status = dict(automated_checks=checks, all_automated_checks_passed=True,
              personal_video_recorded=False, public_post_published=False,
              mentor_repository_access_confirmed=False, full_submission_complete=False)
(OUT / "checks.json").write_text(json.dumps(status, indent=2) + "\n")
print(json.dumps(status, indent=2))
