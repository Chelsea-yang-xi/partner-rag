
"""Compare ordinary vs evidence-first prompting on known failures."""

import json
import re
from copy import deepcopy
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "ml/data/validation.jsonl"
REPORT_DIR = ROOT / "reports"

TARGETS = {
    6: "Returns and RMA",
    8: "Product Safety",
}

EVIDENCE_INSTRUCTION = """
Before answering, find the sentence in DOCUMENT that directly
supports your answer.

Copy that sentence exactly, preserving words such as:
not, without, must, required and prohibited.

If the document explicitly forbids an action, answer No.
If it explicitly permits an action, answer Yes.
If the evidence is insufficient, refuse to answer.

Use this format:

Evidence: <exact sentence from DOCUMENT>
Answer: <short answer based only on that evidence>
"""


def load_experiment():
    reports = sorted(
        REPORT_DIR.glob("lora_smoke_*.json")
    )

    if not reports:
        raise FileNotFoundError("LoRA report not found")

    report = json.loads(
        reports[-1].read_text(encoding="utf-8")
    )

    adapter_path = Path(report["adapter_directory"])

    if not (adapter_path / "adapter_config.json").exists():
        raise FileNotFoundError(
            f"Missing adapter: {adapter_path}"
        )

    return report["model"], adapter_path


def load_cases():
    with DATA_PATH.open(encoding="utf-8") as file:
        return [
            json.loads(line)
            for line in file
            if line.strip()
        ]


def build_messages(case, evidence_first=False):
    messages = deepcopy(case["prompt"])

    if not evidence_first:
        return messages

    for message in messages:
        if message["role"] == "system":
            message["content"] += (
                "\n\n" + EVIDENCE_INSTRUCTION
            )
            break
    else:
        messages.insert(
            0,
            {
                "role": "system",
                "content": EVIDENCE_INSTRUCTION,
            },
        )

    return messages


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

    prompt_length = inputs["input_ids"].shape[-1]

    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=120,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    answer_ids = output[0, prompt_length:]

    return tokenizer.decode(
        answer_ids,
        skip_special_tokens=True,
    ).strip()


def evidence_quote_found(answer, document):
    """
    Checks whether the extracted evidence line is
    an exact substring of the supplied document.

    This does NOT establish logical correctness.
    """
    match = re.search(
        r"(?mi)^Evidence:\s*(.+)$",
        answer,
    )

    if not match:
        return None

    quote = match.group(1).strip().strip(
        ' "\'“”'
    )

    return quote in document


def main():
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS unavailable")

    model_id, adapter_path = load_experiment()
    cases = load_cases()

    tokenizer = AutoTokenizer.from_pretrained(
        model_id
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.float32,
    )

    model = PeftModel.from_pretrained(
        base_model,
        str(adapter_path),
        is_trainable=False,
    ).to("mps")

    model.eval()

    results = []

    for case_number, section in TARGETS.items():
        case = cases[case_number - 1]

        document = case["prompt"][-1]["content"]

        if f"SECTION: {section}" not in document:
            raise ValueError(
                f"Case {case_number} is not {section}"
            )

        expected = case["completion"][0]["content"]

        print("\n" + "=" * 70)
        print(f"CASE {case_number}: {section}")
        print("EXPECTED:", expected)

        for variant in ["base", "lora"]:
            for prompt_style in [
                "original",
                "evidence_first",
            ]:
                messages = build_messages(
                    case,
                    evidence_first=(
                        prompt_style == "evidence_first"
                    ),
                )

                if variant == "base":
                    with model.disable_adapter():
                        answer = generate(
                            model,
                            tokenizer,
                            messages,
                        )
                else:
                    answer = generate(
                        model,
                        tokenizer,
                        messages,
                    )

                quote_found = evidence_quote_found(
                    answer,
                    document,
                )

                print(
                    f"\n[{variant} / {prompt_style}]"
                )
                print(answer)
                print(
                    "Exact evidence quote found:",
                    quote_found,
                )

                results.append({
                    "case": case_number,
                    "section": section,
                    "variant": variant,
                    "prompt_style": prompt_style,
                    "expected": expected,
                    "answer": answer,
                    "exact_evidence_quote_found": quote_found,
                })

    output_path = REPORT_DIR / "grounding_probe.json"

    output_path.write_text(
        json.dumps(
            results,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\nReport:", output_path)


if __name__ == "__main__":
    main()
