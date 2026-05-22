import gc
import sys
import random
from pathlib import Path

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dataset_generation.config import (
    K_CHAINS, DECOYS_PER_CHAIN, DECOY_LENGTH, VALUE_VOCAB,
    LLM_MODELS, LLM_TEST_SIZES,
)
from dataset_generation.graph_generator import generate_dataset
from dataset_generation.dataset import save_instances, load_instances
from LLM_evaluation.prompts import graph_to_equations_prompt, extract_answer

BNB_CONFIG = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)


def evaluate_llm(model_name, model_id, test_sets):
    """
    Load an LLM and evaluate it on all depths with the equations prompt.
    """
    print(f"\n{'='*60}")
    print(f"  Loading {model_name} ({model_id})")
    print(f"{'='*60}")

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=BNB_CONFIG,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.float16,
    )
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results = {}
    for D, instances in sorted(test_sets.items()):
        correct = 0
        total = len(instances)
        errors = []

        pbar = tqdm(instances, desc=f"{model_name} D={D}", leave=True)
        for inst in pbar:
            sys_msg, usr_msg, answer = graph_to_equations_prompt(inst)

            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": usr_msg},
            ]

            try:
                text = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                text = f"{sys_msg}\n\n{usr_msg}\n\nAnswer:"

            inputs = tokenizer(text, return_tensors="pt", truncation=True,
                               max_length=4096).to(model.device)

            with torch.no_grad():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=16,
                    do_sample=False,
                    temperature=1.0,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=False,
                )

            response = tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True,
            ).strip()

            pred = extract_answer(response, 10)  # values 0-9
            if pred == answer:
                correct += 1
            elif len(errors) < 3:
                errors.append((answer, pred, response[:100]))

            pbar.set_postfix(acc=f"{correct}/{total}")

        acc = correct / total
        results[D] = {
            'accuracy': acc,
            'correct': correct,
            'total': total,
            'sample_errors': errors,
        }
        print(f"  D={D}: {correct}/{total} = {acc:.1%}")
        for tgt, pred, resp in errors:
            print(f"    error: expected={tgt}, got={pred}, raw='{resp}'")

    # Cleanup
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return results


def main():
    """Run evaluation for all configured LLM models."""
    random.seed(42)
    RAND_TRANSFORM = lambda val, step: random.randint(0, VALUE_VOCAB - 1)

    DATA_DIR = Path("data")
    DATA_DIR.mkdir(exist_ok=True)

    # Load or generate LLM test sets
    llm_test_sets = {}
    for D, n_samples in LLM_TEST_SIZES.items():
        path = DATA_DIR / f"llm_test_D{D}.pkl"
        if path.exists():
            llm_test_sets[D] = load_instances(path)
        else:
            llm_test_sets[D] = generate_dataset(
                n_samples, D=D, transform_fn=RAND_TRANSFORM,
            )
            save_instances(llm_test_sets[D], path)

    # Evaluate each model
    llm_results = {}
    for name, model_id in LLM_MODELS.items():
        llm_results[name] = evaluate_llm(name, model_id, llm_test_sets)

    # Print summary
    print(f"\n{'='*70}")
    print(" LLM EVALUATION COMPLETE")
    print(f"{'='*70}")
    for name, res in llm_results.items():
        print(f"\n{name}:")
        for D, r in sorted(res.items()):
            print(f"  D={D}: {r['accuracy']:.1%} ({r['correct']}/{r['total']})")


if __name__ == "__main__":
    main()
