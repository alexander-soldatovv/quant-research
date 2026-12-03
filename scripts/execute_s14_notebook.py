"""Build and execute the sprint report notebook; never reopen model selection."""
from pathlib import Path
import sys

import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[1]
path = ROOT / "sprints/s14/research.ipynb"
notebook = nbformat.v4.new_notebook(cells=[
    nbformat.v4.new_markdown_cell("# Спринт 14: PBO, DSR и замороженный холдаут\n\n"
        "Это выполненный отчёт по сохранённым результатам. Пересчёт моделей: "
        "`bash scripts/reproduce_s14.sh`. Исходное открытие холдаута выполнено один раз "
        "после коммита спецификации; воспроизведение не является новым независимым тестом."),
    nbformat.v4.new_code_cell("from pathlib import Path\nimport json\nimport pandas as pd\n"
        "from IPython.display import display, Image\n"
        "ROOT = Path.cwd()\nRESULT = ROOT / 'results'\n"
        "development = json.loads((RESULT/'development.json').read_text())\n"
        "holdout = json.loads((RESULT/'holdout.json').read_text())\n"
        "display(pd.Series(development['selected'], name='Frozen selection'))"),
    nbformat.v4.new_markdown_cell("## Все 32 попытки\n\nНи один вариант не исключён из истории поиска."),
    nbformat.v4.new_code_cell("display(pd.read_csv(RESULT/'variant_metrics.csv').sort_values('sharpe', ascending=False))"),
    nbformat.v4.new_markdown_cell("## PBO и чувствительность к числу блоков\n\n"
        "Общий PBO=0 не доказывает преимущество: объединённая сетка содержит два неоднородных семейства."),
    nbformat.v4.new_code_cell("display(pd.read_csv(RESULT/'pbo_summary.csv'))\n"
        "display(Image(filename=str(ROOT/'figures/pbo_ML.png')))"),
    nbformat.v4.new_code_cell("display(pd.read_csv(RESULT/'dsr_sensitivity.csv'))\n"
        "display(pd.read_csv(RESULT/'dsr_family.csv'))"),
    nbformat.v4.new_markdown_cell("## Единственный финалист на 2024\n\n"
        "Положительного преимущества не подтверждено; слабый результат сохранён без подбора."),
    nbformat.v4.new_code_cell("display(pd.Series(holdout['metrics']))\n"
        "display(pd.Series(json.loads((RESULT/'holdout_receipt.json').read_text())))\n"
        "display(Image(filename=str(ROOT/'figures/holdout.png')))"),
    nbformat.v4.new_code_cell("display(json.loads((RESULT/'independent_accounting.json').read_text()))\n"
        "audit = pd.read_csv(RESULT/'training_audit.csv')\n"
        "display(audit.head())\n"
        "print('HAC t development:', development['hac_t_20'])\n"
        "print('HAC t holdout:', holdout['hac_t_20'])"),
])
notebook.metadata.kernelspec = dict(display_name="Python 3", language="python", name="python3")
manager = KernelManager(kernel_name="python3")
manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
client = NotebookClient(notebook, km=manager, timeout=180, resources={"metadata": {"path": str(path.parent)}})
client.execute(cleanup_kc=True)
for cell in notebook.cells:
    if cell.cell_type == "code":
        assert cell.execution_count is not None
        assert all(output.output_type != "error" for output in cell.outputs)
nbformat.write(notebook, path)
print(f"Executed: {path.name}")
