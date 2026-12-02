
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "ml" / "data"
SEED = 42

SYSTEM_PROMPT = (
    "You are a partner policy assistant. "
    "Answer only using the supplied document. "
    "When the document cannot answer the question, "
    "respond exactly: Not found in handbook. "
    "Otherwise give a concise answer and cite the "
    "source section as (Source: SECTION)."
)

# Every answer is based on the fictional handbook.
EXAMPLES = [
    (
        "Distributor Onboarding",
        "What must a new distributor complete before ordering?",
        "Business verification must be completed before "
        "commercial orders can be processed."
    ),
    (
        "Geographic Sales Territory",
        "Can distributors resell outside their territory?",
        "Cross-border resale outside the approved territory "
        "requires written commercial approval."
    ),
    (
        "Recommended Retail Pricing",
        "Who determines the distributor's resale price?",
        "The distributor remains responsible for independently "
        "determining its resale price, subject to applicable law."
    ),
    (
        "Purchase Orders",
        "When is a purchase order accepted?",
        "An order is accepted only after order confirmation "
        "has been issued."
    ),
    (
        "Payment Terms",
        "What happens if an account has overdue balances?",
        "Overdue balances may result in order suspension "
        "or credit review."
    ),
    (
        "Rebate Policy",
        "What is the qualifying quarterly volume rebate?",
        "Eligible distributors receive a 2% quarterly "
        "volume rebate when qualified sell-through "
        "exceeds EUR 200,000."
    ),
    (
        "Promotional Programs",
        "When must promotional participation be confirmed?",
        "Participation requires confirmation from the "
        "account manager before the promotion begins."
    ),
    (
        "Product Launches",
        "Can a distributor announce a confidential product early?",
        "A distributor must not publish confidential launch "
        "information before the authorized announcement."
    ),
    (
        "Delivery and Logistics",
        "What is the deadline for delivery problem reports?",
        "Delivery problems must be reported within "
        "72 hours after receipt."
    ),
    (
        "Returns and RMA",
        "Can a distributor return a product without authorization?",
        "Products must not be returned without an "
        "approved Return Merchandise Authorization."
    ),
    (
        "Warranty Policy",
        "What warranty applies to eligible robotic vacuums?",
        "Eligible robotic vacuum products include a "
        "two-year limited warranty under the handbook terms."
    ),
    (
        "Customer Data",
        "What customer information may distributors collect?",
        "Only information necessary for legitimate business, "
        "support, fulfillment, or warranty purposes."
    ),
    (
        "Online Marketplace Policy",
        "Can distributors sell through any online marketplace?",
        "Marketplace sales are permitted only where the "
        "marketplace or seller account is approved."
    ),
    (
        "Product Safety",
        "Can distributors resell visibly deformed batteries?",
        "Visibly deformed or seriously damaged batteries "
        "must not be offered for normal resale."
    ),
    (
        "Brand Protection",
        "Can partner store names imply manufacturer ownership?",
        "Store or marketplace names must not falsely imply "
        "ownership by the manufacturer."
    ),
    (
        "Account Suspension",
        "Can an account be suspended for falsified reporting?",
        "An account may be suspended for falsified reporting "
        "or other serious policy violations."
    ),
]

NEGATIVE_QUESTIONS = [
    "How do I fix a bicycle tire?",
    "Who invented the telescope?",
    "What is the population of Norway?",
    "How do you plant tulips?",
    "Why is the sky blue?",
    "How does a refrigerator work?",
    "What is the tallest mountain in Africa?",
    "How do I make espresso?",
    "Which planet has the most rings?",
    "What are the rules of chess?",
    "How fast does a cheetah run?",
    "What time is sunset in Sydney?",
    "Who painted Starry Night?",
    "How do I tune a violin?",
    "What does quantum entanglement mean?",
    "How do I bake banana bread?",
]

# Validation chapters do not appear in training.
VALIDATION_SECTIONS = {
    "Returns and RMA",
    "Warranty Policy",
    "Product Safety",
    "Account Suspension",
}


def read_sections():
    sections = {}
    title = None
    lines = []

    for line in (ROOT / "handbook.md").read_text(
        encoding="utf-8"
    ).splitlines():
        if line.startswith("## "):
            if title:
                sections[title] = "\n".join(lines).strip()
            title = line[3:].strip()
            lines = []
        elif title:
            lines.append(line)

    if title:
        sections[title] = "\n".join(lines).strip()

    return sections


def make_example(section, context, question, answer):
    return {
        "prompt": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"SECTION: {section}\n"
                    f"DOCUMENT:\n{context}\n"
                    f"QUESTION: {question}"
                ),
            },
        ],
        "completion": [
            {"role": "assistant", "content": answer}
        ],
    }


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(
                json.dumps(row, ensure_ascii=False) + "\n"
            )


def main():
    sections = read_sections()
    train = []
    validation = []

    assert len(EXAMPLES) == len(NEGATIVE_QUESTIONS)

    for index, (section, question, answer) in enumerate(
        EXAMPLES
    ):
        if section not in sections:
            raise ValueError(f"Missing section: {section}")

        context = sections[section]
        destination = (
            validation
            if section in VALIDATION_SECTIONS
            else train
        )

        destination.append(
            make_example(
                section,
                context,
                question,
                f"{answer} (Source: {section})",
            )
        )

        destination.append(
            make_example(
                section,
                context,
                NEGATIVE_QUESTIONS[index],
                "Not found in handbook.",
            )
        )

    rng = random.Random(SEED)
    rng.shuffle(train)
    rng.shuffle(validation)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    write_jsonl(OUTPUT_DIR / "train.jsonl", train)
    write_jsonl(
        OUTPUT_DIR / "validation.jsonl", validation
    )

    print(f"Training examples: {len(train)}")
    print(f"Validation examples: {len(validation)}")
    print("Training sections and validation sections are separate.")
    print("Dataset preparation completed.")


if __name__ == "__main__":
    main()
