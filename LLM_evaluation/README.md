# LLM Evaluation

Baseline comparison of local LLMs on the same graph retrieval task.

A plain equations prompt: each graph edge is written as a variable assignment such as `b = a`, source variables get numeric values such as `a = 3`, and the model must return the final numeric value of the target variable.

## Files

- **`prompts.py`** — Prompt serialization functions:
  - `graph_to_equations_prompt()` — Serialize a graph into chained variable assignments
  - `extract_answer()` — Parse integer answer from LLM response
- **`evaluate_llm.py`** — Run evaluation with 4-bit NF4 quantization

## Models Tested

| Model | D=2 | D=4 | D=8 | D=16 |
|---|---|---|---|---|
| Qwen2.5-3B-Instruct | 40% | 31% | 20% | 22% |
| Phi-3.5-mini-instruct | 58% | 50% | 30% | 44% |

Both models use 4-bit quantization (bitsandbytes, NF4) to fit in 8GB VRAM.
