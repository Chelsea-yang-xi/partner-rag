
# Partner Policy RAG Assistant

An experimental AI engineering project for answering questions from a fictional distributor policy handbook.

Built with Python, PyTorch, Hugging Face Transformers, PEFT/LoRA, Qwen2.5-0.5B-Instruct, FastAPI, and pytest.

The project explores retrieval reliability, supervised fine-tuning, factual grounding, refusal behavior, and local model serving.

## 1. Problem

Distributor policy documents contain rules about rebates, warranties, returns, sales territories, and product safety.

A useful assistant should retrieve the relevant policy, answer the question, preserve important conditions and prohibitions, and refuse unsupported requests.

The engineering challenge is not simply generating fluent text. It is determining when an answer is supported by evidence and recognizing when the system fails.

This project uses a fictional handbook for demonstration purposes.

## 2. Architecture

```text
                    Client
                      |
                POST /answer
                      |
               FastAPI / Pydantic
                      |
                RAG Retriever
                      |
             Relevant handbook chunk
                      |
                +-----+------+
                |            |
            Evidence      Generate
              Mode          Mode
                |            |
          Extractive      Qwen Base
            Answer        or LoRA
                |            |
                +-----+------+
                      |
                JSON Response
           answer / evidence / status
```

The retriever uses keyword-based matching with stopword filtering, section-title weighting, and evidence thresholds.

No vector database or external LLM API is required.

## 3. Retrieval Evaluation

A 20-question development set was created with 10 in-scope and 10 out-of-scope questions.

| Metric | Baseline | Improved |
|---|---:|---:|
| Overall pass rate | 65% | 95% |
| Retrieval Hit@1 | 90% | 90% |
| Refusal accuracy | 40% | 100% |

The initial implementation suffered from substring matching and weak relevance filtering.

Changes included whole-word token matching, stopword filtering, and stricter retrieval eligibility rules.

These results describe a development set used during debugging, not an independent generalization benchmark.

One remaining retrieval failure confuses Geographic Sales Territory with Product Launches.

## 4. PyTorch and LoRA Training

A small PyTorch linear classifier was first trained to understand forward passes, loss functions, gradients, and optimization.

Next, Qwen2.5-0.5B-Instruct was loaded locally on Apple Silicon using PyTorch MPS.

A small supervised LoRA experiment was performed using Hugging Face PEFT.

### Training configuration

| Setting | Value |
|---|---|
| Base model | Qwen2.5-0.5B-Instruct |
| Training examples | 24 |
| Validation examples | 8 |
| Training steps | 8 |
| LoRA rank | 4 |
| Learning rate | 2e-4 |
| Sequence limit | 256 tokens |
| Trainable parameters | 270,336 |
| Trainable proportion | 0.0547% |
| Device | Apple Silicon MPS |

Validation loss decreased from 0.7710 to 0.5279.

This was a small training-pipeline experiment. It does not establish improved factual accuracy or model generalization.

## 5. Model Evaluation and Failure Analysis

Base Qwen and LoRA Qwen were compared on the same eight validation examples.

| Metric | Base | LoRA |
|---|---:|---:|
| Exact refusal-decision accuracy | 75% | 87.5% |
| Expected citation match | 0% | 0% |

These metrics have important limitations: refusal-decision accuracy does not establish factual correctness, and citation matching only checks formatting.

Manual error analysis revealed:

- Unauthorized returns: both models incorrectly answered that returns without authorization were allowed.
- Deformed batteries: the base model incorrectly permitted resale; the LoRA model initially refused a question that the handbook answered.
- Out-of-scope questions: LoRA improved adherence to the required refusal response in several examples.

An evidence-first prompting experiment improved some outputs, but did not resolve the unauthorized-return contradiction.

The results demonstrate why lower language-model loss does not guarantee grounded answers.

## 6. REST API

FastAPI exposes two endpoints:

`GET /health`

Returns service status and the number of loaded handbook sections.

`POST /answer`

Accepts a question and a mode:

```json
{
  "question": "How much quarterly rebate do distributors receive?",
  "mode": "evidence"
}
```

Supported modes:

- `evidence`: returns an extractive answer without loading Qwen.
- `generate`: retrieves evidence and generates an answer using Base Qwen or a configured LoRA Adapter.

Responses include the retrieved section, original evidence, retrieval score, model identifier, and verification status.

Generated responses are marked `generated_unverified`.

The service performs no automatic factual verification and must not be used as an authoritative policy decision system.

## 7. Local Setup

Create a Python virtual environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate

python -m pip install \
  pytest fastapi uvicorn httpx \
  torch transformers peft
```

Package compatibility depends on the local Python and operating system versions.

The development experiments used Python 3.14.9, PyTorch 2.15.0, Transformers 5.23.0, and PEFT 0.21.3 on Apple Silicon.

### Run tests

```bash
python -m pytest -v
```

### Start the API

```bash
python -m uvicorn api:app --reload
```

Open the interactive API documentation:

http://127.0.0.1:8000/docs

### Evaluate retrieval

```bash
python evaluate_rag.py
```

### Prepare training data

```bash
python ml/prepare_sft_data.py
```

### Check and run LoRA training

```bash
python ml/train_lora.py --check-data
python ml/train_lora.py --max-steps 8
```

The training script stores LoRA adapters outside the Git repository under the local user cache directory.

### Compare Base and LoRA models

```bash
python ml/compare_models.py
```

### Run grounding experiments

```bash
python ml/grounding_probe.py
```

Apple Silicon MPS is required by the current LoRA training and comparison scripts.

## 8. Testing Strategy

The project combines:

- Retrieval evaluation with labelled questions.
- Regression tests for known retrieval failures.
- API tests using FastAPI TestClient.
- Mocking to isolate model-dependent behavior.
- Actual HTTP integration checks.
- Offline model comparison and manual failure analysis.

Five dedicated API tests passed, and both evidence and Base Qwen generation modes were successfully invoked over HTTP.

LoRA model serving through the HTTP API remains to be verified separately.

## 9. Known Limitations

1. Keyword retrieval cannot reliably capture all semantic relationships.
2. Fine-tuning used a very small synthetic training dataset.
3. Evaluation samples were also used during development.
4. Generated answers can omit policy conditions or contradict explicit prohibitions.
5. Citation formatting is not reliably followed.
6. No automated factual entailment verification is implemented.
7. The API is a local experimental service, not a production deployment.
8. No real online A/B test has been conducted.

## 10. Key Engineering Lessons

- Evaluate retrieval separately from generation.
- A successful HTTP response does not imply a correct answer.
- Lower validation loss does not guarantee factual accuracy.
- Prompt instructions alone cannot enforce business rules.
- Evidence provenance is necessary but does not prove correctness.
- Data contracts and regression tests make ML experiments easier to debug.
- Controlled experiments should isolate one changed variable at a time.

## 11. Future Work

Potential improvements include semantic retrieval, independent holdout evaluation, stronger answer-verification mechanisms, latency benchmarking, and controlled online experimentation.

These are proposed extensions, not implemented features.
