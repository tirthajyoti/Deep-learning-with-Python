"""Execute each teaching notebook in a new kernel; save outputs outside sources."""
import argparse
import os
from pathlib import Path
import shutil
import tempfile
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="artifacts/notebooks")
    parser.add_argument("--ci", action="store_true", help="Use documented small benchmark/training budgets")
    args = parser.parse_args()
    out = Path(args.output_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.environ["MPLBACKEND"] = "module://matplotlib_inline.backend_inline"
    if args.ci:
        os.environ["NOTEBOOK_CI"] = "1"
    notebooks = sorted(p for p in ROOT.rglob("*.ipynb") if "artifacts" not in p.relative_to(ROOT).parts and ".ipynb_checkpoints" not in p.parts and not any(x.startswith(".") for x in p.relative_to(ROOT).parts))
    if not notebooks:
        raise RuntimeError("No notebooks found")
    failures = []
    for p in notebooks:
        with tempfile.TemporaryDirectory(prefix="notebook-regression-") as tmp:
            work = Path(tmp)
            for folder in ("Datasets", "Data", "images", "utils", "scripts"):
                if (ROOT / folder).is_dir():
                    shutil.copytree(ROOT / folder, work / folder)
            # Preserve relative paths for nested course notebooks and their datasets.
            for source in ROOT.rglob("*"):
                if not source.is_file() or source.suffix == ".ipynb" or any(x.startswith(".") or x == "artifacts" for x in source.relative_to(ROOT).parts):
                    continue
                dest = work / source.relative_to(ROOT)
                if not dest.exists():
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, dest)
            cwd = work / p.relative_to(ROOT).parent
            cwd.mkdir(parents=True, exist_ok=True)
            os.environ["PYTHONPATH"] = os.pathsep.join(str(x) for x in (work, work / "utils", work / "scripts"))

            nb = nbformat.read(p, as_version=4)
            try:
                NotebookClient(nb, timeout=240, kernel_name="python3", resources={"metadata": {"path": str(cwd)}}).execute()
            except Exception as exc:
                failures.append(str(p.relative_to(ROOT)))
                print(f"FAIL {p.relative_to(ROOT)}: {exc}", flush=True)
                continue
            target = out / p.relative_to(ROOT)
            target.parent.mkdir(parents=True, exist_ok=True)
            nbformat.write(nb, target)
            print(f"PASS {p.relative_to(ROOT)}", flush=True)

    if failures:
        raise SystemExit(f"Failed notebooks: {failures}")

if __name__ == "__main__":
    main()
