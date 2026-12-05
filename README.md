# nndl-does-depth-know

Does Depth Know? Detecting incorrect answers from how a model's layer-by-layer predictions evolve.

## Setup

**Mac (MPS) / local:**
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -e .
pytest
```

**Colab (CUDA, required for 8-bit / 4-bit):**
```python
!git clone https://github.com/amaan784/nndl-does-depth-know.git
%cd nndl-does-depth-know
!pip install -q -r requirements-cuda.txt -e .
from google.colab import drive; drive.mount('/content/drive')
```

Runs are configured by YAML files in `configs/`. `device: auto` selects cuda, then mps, then cpu.

## Plans

- [Adit: generation, grading, lens, cache](docs/PLAN_ADIT.md)
