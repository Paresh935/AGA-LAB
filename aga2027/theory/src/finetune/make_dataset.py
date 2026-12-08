"""
Make a tiny training set for the fine-tuning demo.

Each example has two parts:

    prompt:  "Question: What is 23 + 45?\nAnswer:"
    answer:  "68"

What we want the model to learn is mainly the FORMAT:
answer in one short line, and then STOP.

A base model already knows small sums. But it does not know when to stop.
It just keeps writing more questions. After fine-tuning, it should give
the answer and then produce the end-of-text token.

We generate the questions with Python, so every answer is surely correct.

Usage:
    python make_dataset.py        # writes qa_train.jsonl
"""

import json
import random


# Settings.
NUM_EXAMPLES = 400
OUTPUT_FILE = "qa_train.jsonl"
SEED = 0

# These questions are used for testing in finetune_lora.py.
# We keep them OUT of the training data, so the test is honest:
# the model has never seen these exact questions during training.
TEST_QUESTIONS = {
    "What is 17 + 26?",
    "What is 81 - 39?",
    "What is 12 * 7?",
}


def make_question(rng):
    # Pick one of three operations, with small numbers.
    op = rng.choice(["+", "-", "*"])
    if op == "+":
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        result = a + b
    elif op == "-":
        a, b = rng.randint(1, 99), rng.randint(1, 99)
        a, b = max(a, b), min(a, b)       # keep the answer non-negative
        result = a - b
    else:
        a, b = rng.randint(2, 20), rng.randint(2, 20)
        result = a * b
    return f"What is {a} {op} {b}?", str(result)


def main():
    rng = random.Random(SEED)
    examples = []
    seen = set()

    while len(examples) < NUM_EXAMPLES:
        question, answer = make_question(rng)
        if question in seen or question in TEST_QUESTIONS:
            continue                       # no duplicates, no test questions
        seen.add(question)
        examples.append({
            "prompt": f"Question: {question}\nAnswer:",
            "answer": answer,
        })

    # JSONL = one JSON object per line. Easy to open and read in class.
    with open(OUTPUT_FILE, "w") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"Wrote {len(examples)} examples to {OUTPUT_FILE}")
    print("First 3 examples:")
    for ex in examples[:3]:
        print(f"  {ex['prompt']!r}  ->  {ex['answer']!r}")


if __name__ == "__main__":
    main()
