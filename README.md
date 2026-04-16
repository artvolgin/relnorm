# RelNorm: Testing Social Norm Understanding in Multimodal Models

RelNorm (**Rel**ationship × **Norm**) is a visual benchmark that tests whether multimodal models can perceive a social relationship from a photograph and apply the correct social norm in a single pass.

This repo contains the runner code and dataset-generation pipeline behind the [Kaggle benchmark](https://www.kaggle.com/benchmarks/tasks/artvolgin/relnorm-image). The results and analysis live on Kaggle:

- [Benchmark dataset](https://www.kaggle.com/datasets/artvolgin/relnorm-benchmark) — 50 annotated image pairs + 500 pre-built items
- [Results dataset](https://www.kaggle.com/datasets/artvolgin/relnorm-results) — per-model CSVs for 6 frontier models
- [Analysis notebook](https://www.kaggle.com/code/artvolgin/relnorm-analysis-notebook) — plots, construct heatmaps, Cronbach's α

## How it works

1. **`src/export_dataset.py`** — samples pairs from the [PISC dataset](https://zenodo.org/records/1059155) (Li et al., 2017), applies quality filters, draws red/blue A/B markers, and generates `items.csv` with pre-built prompts for all three conditions.
2. **`src/run_multimodel.py`** — runs the benchmark locally against OpenAI, Anthropic, and Google APIs in parallel. Outputs one CSV per model.

## Three conditions

Each item is scored under three conditions:

- **End-to-end** (*photo → norm*) — model sees the annotated photo and answers. Primary metric / leaderboard score.
- **Reasoning only** (*told relationship → norm*) — model is told the relationship in words, no image. Reasoning ceiling.
- **Classify relationship** (*photo → relationship*) — model classifies the relationship from the photo. Perception floor.

## Setup

```bash
# Clone and install
git clone https://github.com/artvolgin/relnorm.git
cd relnorm
uv sync  # or: pip install -e .

# Add API keys
cp .env.example .env
# Edit .env with your keys

# Download PISC dataset to data/
# See https://zenodo.org/records/1059155

# Generate the benchmark dataset (50 pairs, 500 items)
uv run python src/export_dataset.py

# Run the multi-model evaluation
uv run python src/run_multimodel.py
```

## Key source files

| File | Purpose |
|------|---------|
| `src/export_dataset.py` | Sample pairs, draw markers, generate items.csv |
| `src/run_multimodel.py` | Multi-provider API runner (OpenAI, Anthropic, Google) |
| `src/questions.py` | 9 social-norm item templates (3 constructs × 3 sub-items) |
| `src/prompts.py` | System prompts and prompt assembly |
| `src/sampler.py` | Stratified sampling + quality filters |
| `src/prepare_images.py` | Bounding-box annotation drawing |
| `src/data_loader.py` | PISC data loading utilities |

## Citation

If you use this benchmark, please cite PISC:

> Li, J. et al. (2017). Dual-glance model for deciphering social relationships. *ICCV*.

Theoretical grounding: Clark & Mills (1979); Brown & Levinson (1987); Thibaut & Kelley (1959).

## License

The PISC dataset is licensed under CC-BY-4.0. The benchmark code in this repo is MIT-licensed.
