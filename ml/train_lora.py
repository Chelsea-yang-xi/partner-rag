
"""Small supervised LoRA training experiment for PartnerRAG."""

import argparse
import json
import random
from datetime import datetime
from pathlib import Path

import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
DATA_DIR = ROOT / "ml" / "data"

MAX_LENGTH = 256
LEARNING_RATE = 2e-4
SEED = 42


def load_jsonl(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset: {path}")

    rows = []

    with path.open(encoding="utf-8") as file:
        for number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid JSON at {path}:{number}"
                    ) from error

    if not rows:
        raise ValueError(f"Empty dataset: {path}")

    return rows


def prepare_messages(record):
    """
    Expected format:
    {
      "prompt": [
        {"role": "system", "content": "..."},
        {"role": "user", "content": "..."}
      ],
      "completion": [
        {"role": "assistant", "content": "..."}
      ]
    }
    """
    if not isinstance(record, dict):
        raise ValueError("Record must be a JSON object")

    prompt = record.get("prompt")
    completion = record.get("completion")

    if not isinstance(prompt, list):
        raise ValueError("'prompt' must be a list")

    if not isinstance(completion, list):
        raise ValueError("'completion' must be a list")

    if not prompt or len(completion) != 1:
        raise ValueError(
            "Expected prompt messages and one assistant completion"
        )

    for message in prompt + completion:
        if (
            not isinstance(message, dict)
            or message.get("role") not in {
                "system", "user", "assistant"
            }
            or not isinstance(message.get("content"), str)
        ):
            raise ValueError(f"Invalid chat message: {message!r}")

    if prompt[-1]["role"] != "user":
        raise ValueError("Last prompt message must be from user")

    if completion[0]["role"] != "assistant":
        raise ValueError("Completion must be from assistant")

    answer = completion[0]["content"]

    if not answer.strip():
        raise ValueError("Assistant answer cannot be empty")

    return prompt, answer


def encode_example(record, tokenizer):
    messages, answer = prepare_messages(record)

    # Convert the input conversation into Qwen chat format.
    prompt_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    # Include the target assistant response.
    full_text = tokenizer.apply_chat_template(
        messages + [
            {"role": "assistant", "content": answer}
        ],
        tokenize=False,
        add_generation_prompt=False,
    )

    # Explicitly tokenize text to get lists of token IDs.
    prompt_ids = tokenizer(
        prompt_text,
        add_special_tokens=False,
    )["input_ids"]

    full_ids = tokenizer(
        full_text,
        add_special_tokens=False,
    )["input_ids"]

    # Check that the full sequence begins with the prompt.
    if full_ids[:len(prompt_ids)] != prompt_ids:
        raise ValueError(
            "Chat template prefix mismatch; "
            "cannot mask labels safely"
        )

    answer_ids = full_ids[len(prompt_ids):]

    if not answer_ids or len(answer_ids) >= MAX_LENGTH:
        raise ValueError(
            "Assistant answer is empty or too long"
        )

    # Keep the end of the prompt, including the question.
    # This is a smoke-test truncation strategy.
    prompt_ids = prompt_ids[
        -(MAX_LENGTH - len(answer_ids)):
    ]

    input_ids = prompt_ids + answer_ids

    # Ignore prompt tokens when calculating training loss.
    labels = (
        [-100] * len(prompt_ids)
        + answer_ids
    )

    assert len(input_ids) == len(labels) <= MAX_LENGTH

    return {
        "input_ids": torch.tensor(
            [input_ids],
            dtype=torch.long,
        ),
        "attention_mask": torch.ones(
            (1, len(input_ids)),
            dtype=torch.long,
        ),
        "labels": torch.tensor(
            [labels],
            dtype=torch.long,
        ),
    }


def evaluate(model, rows, tokenizer, device):
    model.eval()
    losses = []

    with torch.inference_mode():
        for record in rows:
            batch = {
                key: value.to(device)
                for key, value in encode_example(
                    record, tokenizer
                ).items()
            }

            loss = model(**batch).loss
            losses.append(loss.item())

    return sum(losses) / len(losses)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-steps",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--check-data",
        action="store_true",
    )

    args = parser.parse_args()

    if args.max_steps <= 0:
        parser.error("--max-steps must be positive")

    random.seed(SEED)
    torch.manual_seed(SEED)

    # Step 1: Load datasets
    train = load_jsonl(
        DATA_DIR / "train.jsonl"
    )

    validation = load_jsonl(
        DATA_DIR / "validation.jsonl"
    )

    print("Training examples:", len(train))
    print("Validation examples:", len(validation))

    # Step 2: Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    # Step 3: Validate all records BEFORE loading model.
    for split_name, records in [
        ("train", train),
        ("validation", validation),
    ]:
        for index, record in enumerate(records):
            try:
                encode_example(record, tokenizer)
            except (ValueError, KeyError) as error:
                raise ValueError(
                    f"{split_name} record {index}: {error}"
                ) from error

    sample = encode_example(train[0], tokenizer)

    print(
        "Data contract: prompt=list, "
        "completion=list [OK]"
    )

    print(
        "Input shape:",
        tuple(sample["input_ids"].shape),
    )

    print(
        "Supervised tokens:",
        int(
            (sample["labels"] != -100)
            .sum()
            .item()
        ),
    )

    if args.check_data:
        print(
            "Data preflight passed. "
            "No model training performed."
        )
        return

    # Step 4: Select device
    if not torch.backends.mps.is_available():
        raise RuntimeError(
            "MPS unavailable; training not started."
        )

    device = torch.device("mps")
    print("Device:", device)

    # Step 5: Load base model
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
    )

    model.config.use_cache = False

    # Step 6: Add LoRA adapters
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=4,
        lora_alpha=8,
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "v_proj",
        ],
    )

    model = get_peft_model(
        model, lora_config
    )

    model.to(device)

    model.print_trainable_parameters()

    trainable_parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=LEARNING_RATE,
    )

    # Step 7: Measure validation loss before training
    val_loss_before = evaluate(
        model,
        validation,
        tokenizer,
        device,
    )

    print(
        f"Validation loss before: "
        f"{val_loss_before:.4f}"
    )

    # Step 8: Train
    random.shuffle(train)

    train_losses = []
    actual_steps = min(args.max_steps, len(train))

    for step, record in enumerate(
        train[:actual_steps],
        start=1,
    ):
        model.train()

        batch = {
            key: value.to(device)
            for key, value in encode_example(
                record, tokenizer
            ).items()
        }

        optimizer.zero_grad()

        output = model(**batch)
        loss = output.loss

        if not torch.isfinite(loss).item():
            raise RuntimeError(
                f"Non-finite loss at step {step}"
            )

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=1.0,
        )

        optimizer.step()

        train_losses.append(float(loss.item()))

        print(
            f"Step {step}/{actual_steps}: "
            f"loss={loss.item():.4f}"
        )

    # Step 9: Evaluate after training
    val_loss_after = evaluate(
        model,
        validation,
        tokenizer,
        device,
    )

    print(
        f"Validation loss after: "
        f"{val_loss_after:.4f}"
    )

    # Step 10: Save adapter outside Git repository
    run_id = datetime.now().strftime(
        "%Y%m%d-%H%M%S"
    )

    adapter_dir = (
        Path.home()
        / ".cache"
        / "partner-rag"
        / "adapters"
        / run_id
    )

    adapter_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    model.save_pretrained(adapter_dir)

    # Step 11: Save experiment report
    report_dir = ROOT / "reports"
    report_dir.mkdir(exist_ok=True)

    report_path = (
        report_dir / f"lora_smoke_{run_id}.json"
    )

    report = {
        "model": MODEL_ID,
        "device": str(device),
        "training_examples": len(train),
        "validation_examples": len(validation),
        "training_steps": len(train_losses),
        "learning_rate": LEARNING_RATE,
        "lora_rank": 4,
        "max_sequence_length": MAX_LENGTH,
        "validation_loss_before": val_loss_before,
        "validation_loss_after": val_loss_after,
        "training_losses": train_losses,
        "adapter_directory": str(adapter_dir),
        "note": (
            "Small smoke-training experiment. "
            "Loss alone does not establish "
            "improved answer quality."
        ),
    }

    report_path.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nTRAINING COMPLETED")
    print("Adapter:", adapter_dir)
    print("Report:", report_path)


if __name__ == "__main__":
    main()
