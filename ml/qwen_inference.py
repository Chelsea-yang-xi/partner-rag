
import os
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag import load_chunks, retrieve


MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
HANDBOOK = ROOT / "handbook.md"

QUESTIONS = [
    "How much quarterly rebate do distributors receive?",
    "Where may distributors actively market products?",
    "What time should employees sleep?",
]


def select_device():
    if os.getenv("RAG_DEVICE", "").lower() == "cpu":
        return torch.device("cpu")

    if torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def load_model(device):
    print(f"Loading model: {MODEL_ID}")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

    dtype = (
        torch.float16
        if device.type == "mps"
        else torch.float32
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=dtype,
    )

    model = model.to(device)
    model.eval()

    return tokenizer, model


def inspect_tokenization(tokenizer):
    question = QUESTIONS[0]

    token_ids = tokenizer.encode(
        question,
        add_special_tokens=False,
    )

    tokens = tokenizer.convert_ids_to_tokens(token_ids)

    print("\nTOKENIZATION")
    print("Original text:", question)
    print("Token count:", len(token_ids))
    print("Token IDs:", token_ids)
    print("Tokens:", tokens)


def generate_answer(
    question,
    chunks,
    tokenizer,
    model,
    device,
):
    print("\n" + "=" * 60)
    print("QUESTION:", question)

    # 1. Retrieve relevant handbook evidence
    chunk, score, keyword_count = retrieve(
        question, chunks
    )

    if chunk is None:
        print("RETRIEVAL: No sufficiently relevant section")
        print("ANSWER: Not found in handbook.")
        print("LLM CALLED: No")
        return

    section = chunk.splitlines()[0].strip()

    print("RETRIEVED SECTION:", section)
    print("RETRIEVAL SCORE:", score)

    # 2. Create system and user messages
    messages = [
        {
            "role": "system",
            "content": (
                "You are a partner policy assistant. "
                "Answer only using the supplied handbook excerpt. "
                "If the excerpt does not contain the answer, "
                "reply exactly: Not found in handbook. "
                "Otherwise give a concise answer and cite "
                f"the source as (Source: {section})."
            ),
        },
        {
            "role": "user",
            "content": (
                f"DOCUMENT:\n{chunk}\n\n"
                f"QUESTION: {question}"
            ),
        },
    ]

    # 3. Tokenize into a dictionary of tensors
    encoded = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_tensors="pt",
        return_dict=True,
    )

    model_inputs = {
        key: value.to(device)
        for key, value in encoded.items()
    }

    input_ids = model_inputs["input_ids"]
    input_length = input_ids.shape[-1]

    print("INPUT TYPE:", type(encoded).__name__)
    print("INPUT KEYS:", list(model_inputs.keys()))
    print("INPUT TENSOR SHAPE:", tuple(input_ids.shape))
    print("INPUT TOKEN COUNT:", input_length)

    # 4. Generate without computing gradients
    start = time.perf_counter()

    with torch.inference_mode():
        output_ids = model.generate(
            **model_inputs,
            max_new_tokens=100,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    if device.type == "mps":
        torch.mps.synchronize()

    elapsed = time.perf_counter() - start

    # 5. Decode only the newly generated tokens
    new_tokens = output_ids[0, input_length:]

    generated_answer = tokenizer.decode(
        new_tokens,
        skip_special_tokens=True,
    )

    print("ANSWER:", generated_answer)
    print("GENERATED TOKENS:", len(new_tokens))
    print(f"INFERENCE SECONDS: {elapsed:.2f}")
    print("LLM CALLED: Yes")


def main():
    device = select_device()
    tokenizer, model = load_model(device)

    inspect_tokenization(tokenizer)

    chunks = load_chunks(HANDBOOK)

    for question in QUESTIONS:
        generate_answer(
            question,
            chunks,
            tokenizer,
            model,
            device,
        )


if __name__ == "__main__":
    main()
