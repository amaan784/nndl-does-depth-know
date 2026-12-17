# nndl-does-depth-know

Does Depth Know? Detecting incorrect answers from how a model's layer-by-layer predictions evolve.

## Setup

**Mac (MPS) / local:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e .
pytest
```

**Windows:** the runs record the sha256 of the CSVs in `data/`, so those files must keep their Unix line endings. `.gitattributes` does this for new clones. A clone made before that rule needs its copies written again, once. This drops any uncommitted change to them:
```powershell
Remove-Item data/*.csv
git checkout -- data
```

**Colab (CUDA, required for 8-bit / 4-bit):** open `notebooks/colab.ipynb` in Colab (File > Open notebook > GitHub), or set up by hand:
```python
!git clone https://github.com/amaan784/nndl-does-depth-know.git
%cd nndl-does-depth-know
!pip install -q -r requirements-cuda.txt -e .
from google.colab import drive
drive.mount('/content/drive')
```

**Modal (CUDA, every stage of both plans):** `pip install modal==1.6.3`, `modal setup`, then `modal run --detach modal_app.py --stage <stages>`. See [docs/MODAL.md](docs/MODAL.md) for the stages, their order and how to download the results.

Runs are configured by YAML files in `configs/`. `device: auto` selects cuda, then mps, then cpu.

```bash
python scripts/make_splits.py --seed 20261205   # already committed as data/splits.csv
python scripts/run.py --config configs/qwen_fp16_pilot.yaml   # resumable, see docs/PLAN_ADIT.md
```

## Plans

- [Adit: generation, grading, lens, cache](docs/PLAN_ADIT.md)
- [Amaan: features, baselines, detector, main table](docs/PLAN_AMAAN.md)
