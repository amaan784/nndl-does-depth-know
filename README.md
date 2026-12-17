# nndl-does-depth-know

Does Depth Know? Detecting incorrect answers from how a model's layer-by-layer predictions evolve.

A language model builds its answer layer by layer. We read the prediction at every layer with a lens and train a small detector to tell from that path whether the final answer is wrong. The models are Qwen2.5-1.5B-Instruct and SmolLM2-1.7B-Instruct, and the questions come from TriviaQA and Natural Questions.

## Results

AUROC for telling wrong answers from right ones, on questions no method was fitted on. The depth detector was fitted, chosen and frozen on 2,000 other TriviaQA questions, and it goes to Natural Questions unchanged. The tuned lens used 5,000 more, none of them test questions.

| Method | Qwen, TriviaQA | SmolLM2, TriviaQA | Qwen, Natural Questions | SmolLM2, Natural Questions |
|---|---|---|---|---|
| Final confidence | 0.804 | 0.792 | 0.776 | 0.759 |
| Answer log probability | 0.817 | 0.802 | 0.786 | 0.774 |
| Depth detector | 0.835 | 0.813 | 0.817 | 0.786 |
| Output baseline (exploratory) | 0.846 | 0.829 | 0.828 | 0.809 |
| Depth detector minus final confidence | 0.031 (0.019 to 0.043) | 0.022 (0.008 to 0.035) | 0.041 (0.022 to 0.060) | 0.026 (0.008 to 0.045) |
| Depth detector minus output baseline | -0.011 (-0.017 to -0.005) | -0.016 (-0.025 to -0.006) | -0.011 (-0.020 to -0.001) | -0.023 (-0.038 to -0.009) |

There are 3,000 TriviaQA test questions and 3,606 Natural Questions. Brackets are 95% bootstrap intervals over questions.

- **The layers carry a signal, but we found no consistent gain over the final output.** The depth detector beats final confidence and answer log probability for both models and both datasets, though for SmolLM2 the gain over log probability is not clear. The output baseline beats the detector in all four columns. It is the same kind of logistic regression, fitted on the same 1,000 questions as the detector, but it sees only the last layer's entropy, final confidence, answer log probability and the number of answer tokens. Adding layer features to it does not reliably help: of 48 comparisons, 2 show a clear gain and 5 a clear loss.
- **Most of the detector's gain over confidence looks like answer length.** Both models tend to be more confident in longer answers and get fewer of them right. Final confidence and the number of tokens together already score 0.834, 0.823, 0.833 and 0.809 in the four columns. Between answers with the same number of tokens, the detector does not beat final confidence in any column, and for SmolLM2 it is clearly worse.
- **The output baseline came late.** We designed it and the length check after seeing the test results, so both are exploratory. The depth detector is the one we fixed in advance. How early the answer settles, how often it changes and how long it is held are weak signals alone (AUROC 0.51 to 0.61).
- **Semantic entropy.** It needs ten more answers per question, so it was run for Qwen on 500 test questions. It scores 0.854 there, the output baseline 0.862, the depth detector 0.838 and final confidence 0.813. The gap between semantic entropy and the output baseline is not clear.
- **4-bit.** On the 1,378 questions where fp16, 8-bit and 4-bit Qwen give the same answer, 4-bit lowers the detector's AUROC by 0.034 and the output baseline's by 0.032, so the drop is not special to the layers. On all 3,000 the detector stays at 0.835. The second number does not show that the detector is unaffected, because the 4-bit model gets fewer questions right, and the right answers it loses are mostly ones the detector finds hard to tell from errors.
- **Grading.** An answer counts as right only if it equals an accepted answer once case, punctuation and articles are ignored. In an audit of 100 TriviaQA answers marked wrong, about one in ten was right in other words. Claude Opus 5.5 labeled the audit, and a person checked 22 of the rows.

| Folder | What is in it |
|---|---|
| `results/main_table/` | every method on TriviaQA, with intervals |
| `results/transfer/` | the same methods on Natural Questions, and the change from TriviaQA |
| `results/output_baseline/` | the output baseline, layer features added to it, and the answer length check |
| `results/precision/` | fp16, 8-bit and 4-bit Qwen, on matched and on all questions |
| `results/error_analysis/` | answers marked wrong, by confidence, 20 cases with AI-written notes that no person has checked yet, and three example traces |
| `results/lens/`, `results/fp16_runs/` | tuned lens checks and run manifests |
| `data/` | the question splits, the Natural Questions list and the audit |

To rebuild the tables without a GPU, get the raw outputs (`ddk-outputs`, about 1 GB, on the team's Drive and Modal volume), then:
```bash
python scripts/evaluate_precision.py --outputs-root /path/to/ddk-outputs --out-dir results/precision
python scripts/error_analysis.py --outputs-root /path/to/ddk-outputs --out-dir results/error_analysis   # reads the Qwen tokenizer from Hugging Face
python scripts/transfer.py --trivia /path/to/ddk-outputs/main_table --nq /path/to/ddk-outputs/transfer/nq_open --out-dir results/transfer
python scripts/output_baseline.py --outputs-root /path/to/ddk-outputs --out-dir results/output_baseline
python scripts/paper_numbers.py collect --outputs /path/to/ddk-outputs   # copies the main table, lens checks and run manifests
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

Tests: `pytest -q` runs the fast suite. `pytest -m slow` downloads the models, and `pytest -m gpu` needs a GPU.

## Plans

- [Adit: generation, grading, lens, cache](docs/PLAN_ADIT.md)
- [Amaan: features, baselines, detector, main table](docs/PLAN_AMAAN.md)
