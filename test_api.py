
from fastapi.testclient import TestClient

import api


client = TestClient(api.app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["handbook_sections"] > 0


def test_evidence_mode_returns_source():
    response = client.post(
        "/answer",
        json={
            "question": (
                "How much quarterly rebate "
                "do distributors receive?"
            )
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["mode"] == "evidence"
    assert body["status"] == "extractive_unverified"
    assert body["retrieved_section"] == "Rebate Policy"
    assert "2%" in body["retrieved_evidence"]


def test_no_evidence_skips_generation(monkeypatch):
    def fail_if_called(*args):
        raise AssertionError(
            "The LLM must not be loaded"
        )

    monkeypatch.setattr(
        api, "generate_qwen", fail_if_called
    )

    response = client.post(
        "/answer",
        json={
            "question": (
                "What is the capital of Brazil?"
            ),
            "mode": "generate",
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "no_evidence"


def test_generated_answer_is_labelled_unverified(
    monkeypatch,
):
    monkeypatch.setattr(
        api,
        "generate_qwen",
        lambda *args: (
            "Example answer",
            "qwen-base",
        ),
    )

    response = client.post(
        "/answer",
        json={
            "question": (
                "How much quarterly rebate "
                "do distributors receive?"
            ),
            "mode": "generate",
        },
    )

    assert response.status_code == 200
    assert (
        response.json()["status"]
        == "generated_unverified"
    )
    assert response.json()["answer"] == "Example answer"


def test_blank_question_rejected():
    response = client.post(
        "/answer",
        json={"question": "   "},
    )

    assert response.status_code == 422
