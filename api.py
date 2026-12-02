
"""Experimental Partner Policy RAG API."""

import os
import threading
from functools import lru_cache
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import answer as extract_answer
from rag import load_chunks, retrieve


ROOT = Path(__file__).resolve().parent
CHUNKS = load_chunks(ROOT / "handbook.md")

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
GENERATION_LOCK = threading.Lock()

app = FastAPI(
    title="Partner Policy RAG — Experimental",
    version="0.1.0",
)


class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=3,
        max_length=500,
    )
    mode: Literal["evidence", "generate"] = "evidence"


class AnswerResponse(BaseModel):
    question: str
    mode: str
    status: str
    answer: str
    retrieved_section: str | None
    retrieved_evidence: str | None
    retrieval_score: int | None
    model: str | None


@lru_cache(maxsize=1)
def load_generator():
    """Load Qwen only when generation is requested."""
    import torch

    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
    )

    device = torch.device(
        "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_ID
    )

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        dtype=torch.float32,
    )

    adapter_dir = os.environ.get(
        "RAG_ADAPTER_DIR"
    )

    if adapter_dir:
        if not (
            Path(adapter_dir) / "adapter_config.json"
        ).is_file():
            raise FileNotFoundError(
                "LoRA adapter directory is invalid"
            )

        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            adapter_dir,
            is_trainable=False,
        )

        variant = "qwen-lora"
    else:
        variant = "qwen-base"

    model = model.to(device)
    model.eval()

    return tokenizer, model, device, variant


def generate_qwen(question, evidence, section):
    """Generate an experimental, unverified answer."""
    import torch

    messages = [
        {
            "role": "system",
            "content": (
                "Answer only using the supplied document. "
                "If it does not support an answer, reply "
                "exactly: Not found in handbook. "
                "Respect prohibitions such as 'must not'. "
                "Do not invent policy details."
            ),
        },
        {
            "role": "user",
            "content": (
                f"DOCUMENT:\n{evidence}\n\n"
                f"QUESTION: {question}"
            ),
        },
    ]

    # Protect shared local model access.
    with GENERATION_LOCK:
        tokenizer, model, device, variant = (
            load_generator()
        )

        encoded = tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        )

        inputs = {
            key: value.to(device)
            for key, value in encoded.items()
        }

        prompt_length = (
            inputs["input_ids"].shape[-1]
        )

        with torch.inference_mode():
            tokens = model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )

        generated = tokenizer.decode(
            tokens[0, prompt_length:],
            skip_special_tokens=True,
        ).strip()

    return generated, variant


@app.get("/health")
def health():
    return {
        "status": "ok",
        "handbook_sections": len(CHUNKS),
    }


@app.post(
    "/answer",
    response_model=AnswerResponse,
)
def answer_question(request: QuestionRequest):
    question = request.question.strip()

    if len(question) < 3:
        raise HTTPException(
            status_code=422,
            detail="Question is too short",
        )

    chunk, score, _ = retrieve(
        question, CHUNKS
    )

    # Refuse before calling the language model.
    if chunk is None:
        return AnswerResponse(
            question=question,
            mode=request.mode,
            status="no_evidence",
            answer="Not found in handbook.",
            retrieved_section=None,
            retrieved_evidence=None,
            retrieval_score=None,
            model=None,
        )

    section = chunk.splitlines()[0].strip()

    if request.mode == "evidence":
        response_text = extract_answer(
            question, CHUNKS
        )

        status = "extractive_unverified"
        variant = None

    else:
        try:
            response_text, variant = generate_qwen(
                question, chunk, section
            )
        except FileNotFoundError as error:
            raise HTTPException(
                status_code=503,
                detail="Configured adapter not available",
            ) from error

        status = "generated_unverified"

    return AnswerResponse(
        question=question,
        mode=request.mode,
        status=status,
        answer=response_text,
        retrieved_section=section,
        retrieved_evidence=chunk,
        retrieval_score=score,
        model=variant,
    )
