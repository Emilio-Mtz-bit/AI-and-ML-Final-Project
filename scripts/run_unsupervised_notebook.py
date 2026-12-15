"""Run a COPY of the teammate's unsupervised notebook locally to produce the shared files.

The notebook was run in Colab, so its outputs (universe.csv, ratios.parquet, clusters.parquet,
models/peer_model.joblib) are not in this folder. This script:
  * reads ML_FinalProject_Unsupervised_v2.ipynb (never modifies it),
  * replaces the hard-coded SEC name/email in the first cell with SEC_IDENTITY from .env
    (passed as environment variables, so the identity is not written into the executed copy),
  * executes the copy in data/shared/notebook_run/ (its working folder: sec_facts/, models/, outputs),
  * copies the outputs into data/shared/ for the RAG + agent layer.

Usage:  .venv-rag/bin/python scripts/run_unsupervised_notebook.py
"""
from __future__ import annotations

import os
import re
import shutil
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

SOURCE = config.ROOT / "ML_FinalProject_Unsupervised_v2.ipynb"
RUN_DIR = config.SHARED / "notebook_run"
OUTPUTS = {  # file produced by the notebook (relative to RUN_DIR) -> name in data/shared/
    "universe.csv": "universe.csv",
    "ratios.parquet": "ratios.parquet",
    "clusters.parquet": "clusters.parquet",
    "models/peer_model.joblib": "peer_model.joblib",
}


def main() -> None:
    ident = config.sec_identity()
    email = next(t for t in ident.split() if "@" in t)
    name = " ".join(t for t in ident.split() if t != email)
    os.environ.update({"SEC_NAME": name, "SEC_EMAIL": email, "MPLBACKEND": "Agg"})

    nb = nbformat.read(SOURCE, as_version=4)
    first = next(c for c in nb.cells if c.cell_type == "code")
    src, n = re.subn(r'^NAME\s*=.*$', 'NAME = os.environ["SEC_NAME"]', first.source, flags=re.M)
    src, m = re.subn(r'^EMAIL\s*=.*$', 'EMAIL = os.environ["SEC_EMAIL"]', src, flags=re.M)
    assert n == 1 and m == 1, "could not find the NAME / EMAIL lines in the first cell"
    first.source = "import os\n" + src

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    NotebookClient(nb, timeout=3600, kernel_name="python3",
                   resources={"metadata": {"path": str(RUN_DIR)}}).execute()
    nbformat.write(nb, RUN_DIR / "ML_FinalProject_Unsupervised_v2_executed.ipynb")
    print(f"Notebook executed in {time.time() - t0:.0f}s")

    for produced, target in OUTPUTS.items():
        src_path = RUN_DIR / produced
        if src_path.exists():
            shutil.copy2(src_path, config.SHARED / target)
            print(f"copied {produced} -> data/shared/{target}")
        else:
            print(f"MISSING: {produced}")


if __name__ == "__main__":
    main()
