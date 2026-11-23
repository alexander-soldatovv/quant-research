"""Execute deliverable notebooks using this project's Python interpreter."""
from pathlib import Path
import sys
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("optimizer_backtest.ipynb", "bias_test.ipynb", "leakage_demo.ipynb")

def main():
    for name in NAMES:
        path = ROOT / "sprints/s12" / name
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        manager = KernelManager(kernel_name="python3")
        manager.kernel_spec.argv = [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"]
        client = NotebookClient(notebook, km=manager, timeout=180,
                                resources={"metadata": {"path": str(path.parent)}})
        client.execute(cleanup_kc=True)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                assert cell.execution_count is not None
                assert all(o.output_type != "error" for o in cell.outputs)
        nbformat.write(notebook, path)
        print(f"Executed and saved outputs: {name}", flush=True)

if __name__ == "__main__":
    main()
