
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag import get_keywords


DATA_DIR = ROOT / "ml" / "data"
REPORT_PATH = ROOT / "reports" / "pytorch_scope_lab.json"

torch.manual_seed(42)


def extract_features(record):
    """
    Convert one labelled Q&A example into
    numerical features and a binary label.
    """
    content = record["prompt"][-1]["content"]

    header, separator, remainder = content.partition(
        "\nDOCUMENT:\n"
    )

    if not separator or not header.startswith("SECTION: "):
        raise ValueError("Invalid training record format")

    body, separator, question = remainder.rpartition(
        "\nQUESTION: "
    )

    if not separator:
        raise ValueError("Missing question")

    section = header.removeprefix("SECTION: ").strip()

    question_words = set(get_keywords(question))
    title_words = set(get_keywords(section))
    body_words = set(get_keywords(body))

    title_matches = len(question_words & title_words)
    body_matches = len(question_words & body_words)

    coverage = len(
        question_words & (title_words | body_words)
    ) / max(len(question_words), 1)

    features = [
        float(title_matches),
        float(body_matches),
        float(coverage),
    ]

    expected_answer = record["completion"][0]["content"]

    label = (
        0.0
        if expected_answer.strip() == "Not found in handbook."
        else 1.0
    )

    return features, label


def load_data(filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(
            f"{path} does not exist. "
            "Run prepare_sft_data.py first."
        )

    rows = [
        json.loads(line)
        for line in path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    parsed = [extract_features(row) for row in rows]

    features = torch.tensor(
        [item[0] for item in parsed],
        dtype=torch.float32,
    )

    labels = torch.tensor(
        [[item[1]] for item in parsed],
        dtype=torch.float32,
    )

    return features, labels


def accuracy(model, features, labels):
    model.eval()

    with torch.no_grad():
        logits = model(features)
        probabilities = torch.sigmoid(logits)
        predictions = (probabilities >= 0.5).float()

        return (
            predictions == labels
        ).float().mean().item()


def main():
    train_x, train_y = load_data("train.jsonl")
    val_x, val_y = load_data("validation.jsonl")

    print("Training shape:", tuple(train_x.shape))
    print("Validation shape:", tuple(val_x.shape))

    # Three numerical inputs, one prediction.
    model = torch.nn.Linear(3, 1)

    loss_function = torch.nn.BCEWithLogitsLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.05,
    )

    history = []

    for epoch in range(101):
        model.train()

        # 1. Reset previous gradients
        optimizer.zero_grad()

        # 2. Forward pass
        logits = model(train_x)

        # 3. Calculate prediction error
        loss = loss_function(logits, train_y)

        # 4. Calculate gradients
        loss.backward()

        # 5. Update model parameters
        optimizer.step()

        if epoch % 20 == 0:
            train_acc = accuracy(
                model, train_x, train_y
            )

            val_acc = accuracy(
                model, val_x, val_y
            )

            result = {
                "epoch": epoch,
                "loss": round(loss.item(), 5),
                "train_accuracy": round(train_acc, 4),
                "validation_accuracy": round(val_acc, 4),
            }

            history.append(result)

            print(result)

    report = {
        "model": "PyTorch linear binary classifier",
        "purpose": "Training fundamentals demonstration",
        "training_examples": len(train_y),
        "validation_examples": len(val_y),
        "learning_rate": 0.05,
        "seed": 42,
        "features": [
            "title_matches",
            "body_matches",
            "keyword_coverage",
        ],
        "history": history,
        "note": (
            "Tiny synthetic dataset. Results do not "
            "establish generalization or production readiness."
        ),
    }

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    REPORT_PATH.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\nLearned weights:")
    print(model.weight.detach().tolist())

    print("Learned bias:")
    print(model.bias.detach().tolist())

    print("\nReport:", REPORT_PATH)


if __name__ == "__main__":
    main()
