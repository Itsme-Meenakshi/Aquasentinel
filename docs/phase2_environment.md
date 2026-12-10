# Phase 2 CPU environment

The existing Windows virtual environment uses Python 3.11.9. The exact installed package snapshot is [requirements-phase2-windows-cpu.txt](../requirements-phase2-windows-cpu.txt), captured with `python -m pip freeze --all`. It includes scikit-learn 1.9.1, PyTorch 2.14.1+cpu, TorchVision 0.29.1+cpu and Streamlit 1.66.1. The active environment was kept as installed.

For a separate Windows environment with Python 3.11.9 selected, the restoration commands are:

```powershell
py -3.11 --version
py -3.11 -m venv .venv-restore
.\.venv-restore\Scripts\python.exe -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-phase2-windows-cpu.txt
.\.venv-restore\Scripts\python.exe -m pip check
```

This is an installed-version snapshot. Restoration was not attempted in Phase 2. Use trusted artifacts and the dependencies that produced them. Joblib and scikit-learn artifacts are sensitive to version changes. Phase 1 recorded a compatibility refit that overwrote the active working Twin model when prediction failed. The original Git version and refitted working version were preserved locally under `.git/phase2-local-checkpoint/`. The directory also holds the SHA-256 inventory of 547 existing files under `data/`, `artifacts/` and `reports/`. The tag `phase2-baseline-60147ad` checkpoints the committed code. Run application checks from a temporary copy containing its own Twin artifacts.

Camera inference requires the matching model metadata and weights from the same checkpoint, CPU-compatible PyTorch/TorchVision, and the existing `other_fish=0` and `pufferfish=1` mapping.
