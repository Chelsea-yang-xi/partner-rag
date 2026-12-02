
import json
import time
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_PATH = ROOT / "ml/data/validation.jsonl"
REPORTS_DIR = ROOT / "reports"

REFUSAL = "Not found in handbook."


def load_experiment():
    reports = sorted(
        REPORTS_DIR.glob("lora_smoke_*.json")
    )

    if not reports:
        raise FileNotFoundError(
            "No LoRA training report found."
        )

    report_path = reports[-1]
    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    adapter_path = Path(report["adapter_directory"])

    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Missing LoRA adapter: {adapter_path}"
        )

    print("Experiment:", report_path.name)
    print("Adapter:", adapter_path)

    return adapter_path


def load_cases():
    with DATA_PATH.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def generate(model, tokenizer, messages):
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    inputs = {
        key: value.to("mps")
        for key, value in encoded.items()
    }

    input_length = inputs["input_ids"].shape[-1]

    torch.mps.synchronize()
    start = time.perf_counter()

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=96,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    torch.mps.synchronize()
    elapsed = time.perf_counter() - start

    new_tokens = output[0, input_length:]

    text = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
    ).strip()

    return {
        "answer": text,
        "latency_seconds": round(elapsed, 3),
    }


def score_case(expected, actual):
    expected_refusal = expected.strip() == REFUSAL
    actual_refusal = actual.strip() == REFUSAL

    # Compare refusal behavior.
    refusal_correct = (
        actual_refusal == expected_refusal
    )

    # Extract the expected source citation, if present.
    citation_correct = None

    if not expected_refusal:
        marker = "(Source: "
        if marker in expected:
            expected_source = (
                expected.rsplit(marker, 1)[1]
                .split(")", 1)[0]
            )
            citation_correct = (
                f"(Source: {expected_source})" in actual
            )

    return {
        "refusal_correct": refusal_correct,
        "citation_correct": citation_correct,
    }


def summarize(rows, variant):
    scores = [row[variant]["score"] for row in rows]

    citation_scores = [
        score["citation_correct"]
        for score in scores
        if score["citation_correct"] is not None
    ]

    return {
        "refusal_decision_accuracy": round(
            sum(score["refusal_correct"] for score in scores)
            / len(scores),
            4,
        ),
        "citation_match_rate": (
            round(
                sum(citation_scores) / len(citation_scores),
                4,
            )
            if citation_scores else None
        ),
    }


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS GPU is required.")

    adapter_path = load_experiment()
    cases = load_cases()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
    )

    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=False,
    ).to("mps")

    model.eval()

    results = []

    for index, case in enumerate(cases, start=1):
        expected = case["completion"][0]["content"]

        # A: Original model, with the adapter disabled
        with model.disable_adapter():
            base = generate(
                model, tokenizer, case["prompt"]
            )

        # B: Same model, with the LoRA adapter enabled
        fine_tuned = generate(
            model, tokenizer, case["prompt"]
        )

        base["score"] = score_case(
            expected, base["answer"]
        )

        fine_tuned["score"] = score_case(
            expected, fine_tuned["answer"]
        )

        row = {
            "id": index,
            "question": case["prompt"][-1]["content"],
            "expected": expected,
            "base": base,
            "fine_tuned": fine_tuned,
        }

        results.append(row)

        print(f"\nCASE {index}")
        print("EXPECTED:", expected)
        print("BASE:", base["answer"])
        print("LORA:", fine_tuned["answer"])

    report = {
        "model": MODEL_ID,
        "adapter": str(adapter_path),
        "dataset": "validation.jsonl",
        "note": (
            "Development-set comparison, not an "
            "independent test or online A/B test. "
            "Metrics do not establish factual correctness."
        ),
        "base_summary": summarize(results, "base"),
        "fine_tuned_summary": summarize(
            results, "fine_tuned"
        ),
        "cases": results,
    }

    path = REPORTS_DIR / "model_comparison.json"
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\nBASE:", report["base_summary"])
    print("LORA:", report["fine_tuned_summary"])
    print("Saved:", path)


if __name__ == "__main__":
    main()
