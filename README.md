# SensorStream-Transformer

SensorStream-Transformer is a modular research framework for multi‑modal time‑series estimation.  
It implements the Subchannel Hierarchical Input Embedding (SHIE) and Repetitive
Cross‑Modal Fusion Transformer (RCFT) modules and includes end‑to‑end pipelines
for datasets such as DSSE, PAMAP, cognitive load and room occupancy.

## Features

- **Pluggable architectures** – combine SHIE, RCFT, LSTM standard Transformers.
- **Hierarchical embeddings** – `FeatureEmbeddingLayers.AdvancedEmbeddingLayer`
  expands each sub‑channel, aggregates per channel and projects to the final
  modality space, limiting the impact of missing signals.
- **Cross‑modal fusion** – `AttentionModels.AttentionFFN` alternates temporal
  processing with modality‑wise multi‑head attention to exchange cues across
  streams while keeping causality.
- **Data augmentation pipeline** – `DatasetTransformation.DictRandomEnhancement`
  injects masks, low‑amplitude noise and sporadic large perturbations for
  robustness studies.
- **Example training scripts** for each task in `external_scripts/` and unit tests
  under `test/`.

## Project Layout

```
src/                Core library code
  DLTransformer/    Data pipeline, models and training utilities
external_scripts/   Stand‑alone training scripts
test/               Minimal regression tests
```

## Installation

The project targets Python 3.10+. Using [uv](https://github.com/astral-sh/uv)
for fast dependency management is recommended:

```bash
# install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh
# install the package in editable mode
uv pip install -e .
```

## Usage

The library can be used directly in Python or via the example scripts.

```python
from DLTransformer.DataPipeline import PamapDataset
from DLTransformer.Model import EstimationModel
from pathlib import Path

path = Path("path/data/dir")
# build a dataset
dataset = PamapDataset(path, time_steps=25, lag=60)

# construct a model (e.g. SHIE‑RCFT‑Transformer)
model = EstimationModel(...)
```

Training scripts in `external_scripts/` demonstrate full experiments. For
instance:

```bash
python external_scripts/Pamap/PamapTrainingScript.py \
  --model_config_path configs/model_config.yaml \
  --data_config_path configs/data_config.yaml \
  --project_name "anonymous-project" \
  --model_type "SHIE-RCFT-Transformer"
```

## Testing

Run the unit tests with [`uv`](https://github.com/astral-sh/uv) and the built-in
`unittest` runner:

```bash
uv run python -m unittest discover -s test/model_related -t . -v
```

## Device compatibility (Apple MPS)

On Apple Silicon/macOS using the MPS (Metal Performance Shaders) backend, PyTorch's scaled_dot_product_attention can
behave inconsistently when the Query/Key (Q,K) dimensions differ from the Value (V) dimensions. In such cases, the MPS
backend may return tensors with incorrect shapes. As a result, configurations where Q,K differ from V are not supported
on Apple MPS for this repository.

Supported backends:

- CPU: fully supported
- NVIDIA GPU/CUDA: fully supported

Recommendation: If you encounter shape/dimension issues on macOS with device="mps", switch to CPU or CUDA for these
models/configurations.

## License

This project is released under the MIT License. The software is provided **"AS IS"**, without any kind of warranty, as
described in the license text.

## LLM Usage & Disclaimer

All concepts, architecture, and idea formulation for this project were created by the author **without** the use of
large language models (LLMs).

LLMs (such as GPT‑Codex) were used only as an additional safety net for:

- suggesting improvements to unit tests,
- helping to spot potential bugs or mistakes,
- generate commit messages,
- and providing debugging hints or alternative code snippets.

LLM suggestions are **never** accepted automatically. Every piece of LLM-generated output is:

1. Reviewed by the author, and
2. Only adopted after the author has verified and, when necessary, edited it.

The README was also partially drafted with LLM assistance and then reviewed by the author for accuracy. Because LLMs can
occasionally produce inaccurate or misleading information, you should independently verify any critical details.

Nothing in this section changes or extends the MIT License: no guarantees or additional warranties are provided beyond
those (or lack thereof) stated in the license.