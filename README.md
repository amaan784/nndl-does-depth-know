# nndl-does-depth-know

Does Depth Know? Detecting incorrect answers from how a model's layer-by-layer predictions evolve.

A language model builds its answer layer by layer. We read the prediction at every layer with a lens and train a small detector to tell from that path whether the final answer is wrong. The models are Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct, and the questions come from TriviaQA and Natural Questions.

## Results

AUROC for telling wrong answers from right ones, on questions the detector never saw. It was fitted, chosen and frozen on 2,000 other TriviaQA questions, and it goes to Natural Questions unchanged.

| Method | Qwen, TriviaQA | SmolLM2, TriviaQA | Qwen, Natural Questions | SmolLM2, Natural Questions |
|---|---|---|---|---|
| Final confidence | 0.804 | 0.792 | 0.776 | 0.759 |
| Answer log probability | 0.817 | 0.802 | 0.786 | 0.774 |
| Our detector | 0.835 | 0.813 | 0.817 | 0.786 |
| Detector gain over final confidence | 0.031 (0.019 to 0.043) | 0.022 (0.008 to 0.035) | 0.041 (0.022 to 0.060) | 0.026 (0.008 to 0.045) |

There are 3,000 TriviaQA test questions and 3,606 Natural Questions. Brackets are 95% bootstrap intervals over questions.

- **Depth helps, a little.** The gain over final confidence is small but clear for both models and both datasets. Answer log probability is the stronger simple baseline, and the gain over it is smaller. The gain comes from the entropy of each layer's prediction. How early the answer settles, how often it changes and how long it is held are weak signals alone (AUROC 0.51 to 0.61).
- **Semantic entropy does at least as well.** It needs ten more answers per question, so it was run for Qwen on 500 test questions. It scores 0.854 there, the detector 0.838 and final confidence 0.813. On those 500 questions the detector's gain over confidence is not clear (0.025, -0.003 to 0.055).
- **4-bit.** On the 1,378 questions where fp16, 8-bit and 4-bit Qwen give the same answer, 4-bit lowers the detector's AUROC by 0.034. On all 3,000 it stays at 0.835. The second number does not show that the detector is unaffected, because 4-bit also makes more errors that are easy to flag.
- **Grading.** An answer counts as right only if it matches an accepted answer exactly. In an audit of 100 answers marked wrong, about one in ten was right in other words.

| Folder | What is in it |
|---|---|
| `results/main_table/` | every method on TriviaQA, with intervals |
| `results/transfer/` | the same methods on Natural Questions, and the change from TriviaQA |
| `results/precision/` | fp16, 8-bit and 4-bit Qwen, on matched and on all questions |
| `results/error_analysis/` | answers marked wrong, by confidence, 20 reviewed cases and three example traces |
| `results/lens/`, `results/fp16_runs/` | tuned lens checks and run manifests |
| `data/` | the question splits, the Natural Questions list and the audit |

To rebuild the tables without a GPU, download the raw outputs (`ddk-outputs`, about 1 GB, see [docs/MODAL.md](docs/MODAL.md)), then:
```bash
python scripts/evaluate_precision.py --outputs-root /path/to/ddk-outputs --out-dir results/precision
python scripts/error_analysis.py --outputs-root /path/to/ddk-outputs --out-dir results/error_analysis
python scripts/paper_numbers.py collect --outputs /path/to/ddk-outputs   # main table, lens checks, run manifests
python scripts/paper_numbers.py write                                    # one LaTeX macro per paper number
```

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

Tests: `pytest -q` runs the fast suite. `pytest -m slow` downloads the models, and `pytest -m gpu` needs CUDA.

## Plans

- [Adit: generation, grading, lens, cache](docs/PLAN_ADIT.md)
- [Amaan: features, baselines, detector, main table](docs/PLAN_AMAAN.md)
