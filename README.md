# Graph Retrieval Experiments

Experimental verification of the **step-function hypothesis** for Transformer depth on graph retrieval tasks

## Hypothesis

A Transformer with `L` layers can solve graph retrieval on chains of depth `D` if and only if `L >= ceil(log2(D))`. The accuracy exhibits a sharp step-function transition at this threshold.

## Key Results

| | D=2 | D=4 | D=8 | D=16 |
|---|---|---|---|---|
| **Graph transformer (best L≥thr)** | 100% | 96.2% | 90.9% | 90.2% |
| **Qwen2.5-3B** | 40% | 31% | 20% | 22% |
| **Phi-3.5-mini** | 58% | 50% | 30% | 44% |
| Random baseline | 10% | 10% | 10% | 10% |

## Project Structure

```
Experiments/
├── dataset_generation/     # Graph generation and PyTorch Dataset
│   ├── config.py           # All shared constants and hyperparameters
│   ├── graph_generator.py  # Graph generation functions
│   └── dataset.py          # GraphRetrievalDataset + save/load utilities
├── models/                 # Model architecture and training
│   ├── transformer.py      # GraphRetrievalTransformer (pointer-based)
│   ├── train.py            # Training loop with IC auxiliary loss
│   ├── evaluate.py         # Test set evaluation
│   ├── run_experiment_edge.py     # Experiment A: with edge_proj
│   └── run_experiment_noedge.py   # Experiment A2: without edge_proj
├── LLM_evaluation/         # LLM baseline comparison
│   ├── prompts.py          # Prompt serialization as chained variable assignments
│   └── evaluate_llm.py     # LLM evaluation loop
├── plots/                  # All visualization scripts
│   ├── plot_graph_examples.py     # Graph examples in the same style as the thesis figure
│   ├── plot_training_curves.py    # Training curves, heatmaps, and IC emergence from checkpoints
│   ├── plot_edge_ablation.py      # edge_proj vs no-edge comparison from checkpoints
│   └── plot_llm_comparison.py     # Our model vs LLM bar chart from saved summary numbers
├── checkpoints-multi-D/    # Checkpoints: edge_proj enabled
├── checkpoints-multi-D-noedge/  # Checkpoints: edge_proj disabled
└── graph_retrieval.ipynb   # Original notebook (all experiments)
```

## Quick Start

### 1. Generate datasets

```bash
cd Experiments
python dataset_generation/dataset.py
```

This creates `data/` with train and test pickle files for each depth D.

### 2. Run experiments

```bash
# Experiment A: with edge_proj (verifies step-function)
python models/run_experiment_edge.py

# Experiment A2: without edge_proj (ablation)
python models/run_experiment_noedge.py
```

### 3. Evaluate LLMs

```bash
python LLM_evaluation/evaluate_llm.py
```

### 4. Generate plots

```bash
python plots/plot_graph_examples.py
python plots/plot_training_curves.py
python plots/plot_edge_ablation.py
python plots/plot_llm_comparison.py
```

`plot_training_curves.py` and `plot_edge_ablation.py` load saved checkpoint files.
`plot_graph_examples.py` builds illustrative graphs directly.
`plot_llm_comparison.py` uses the recorded final accuracy numbers stored in the script.

## Architecture

**GraphRetrievalTransformer** is a node-level Graph Transformer:

- **Input**: `value_embed(f(v)) + node_id_embed(v) + query_marker`
- **edge_proj**: 1-hop neighbour aggregation (gives +1 effective depth)
- **Core**: L Pre-LN Transformer encoder layers (GELU, d=128, 8 heads)
- **Output**: Pointer mechanism — dot-product between start-node query and all-node keys
- **IC heads**: After each layer l, auxiliary pointer predicting node v_l

## Requirements

- Python 3.10+
- PyTorch 2.x with CUDA
- networkx, matplotlib, numpy, tqdm
- For LLM evaluation: transformers, bitsandbytes (4-bit quantization)
