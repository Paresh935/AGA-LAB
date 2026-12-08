"""
In-context learning (few-shot prompting) versus fine-tuning.

In-context learning: we put a few solved examples IN THE PROMPT.
No weights change. The model only reads the examples and continues the pattern.

    Question: What is 23 + 45?        <- example 1 (a "shot")
    Answer: 68

    Question: What is 50 - 12?        <- example 2
    Answer: 38

    Question: What is 17 + 26?        <- the real question
    Answer:

We try 0, 1, 3 and 8 examples, and for each we measure:
    accuracy  - is the first line of the output the right number?
    stopped   - did the model produce end-of-text right after the answer?
    prompt    - average prompt length in tokens (the cost we pay on EVERY call)

Run it twice for the class:
    1. ADAPTER_FILE = None                 -> base model
    2. ADAPTER_FILE = "lora_adapter.pt"    -> fine-tuned model, same questions

Run make_dataset.py first (we take the examples from qa_train.jsonl).

Usage:
    python in_context_demo.py
"""

import json
import platform
import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from make_dataset import make_question

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()


MODEL_ID = "Qwen/Qwen2.5-0.5B"     # base model (not -Instruct)
LOCAL_FILES_ONLY = True            # False = download the model the first time
ADAPTER_FILE = None                # or "lora_adapter.pt" to test the fine-tuned model

DATA_FILE = "qa_train.jsonl"       # source of the in-prompt examples
SHOT_COUNTS = [0, 1, 3, 8]         # how many examples to put in the prompt
NUM_TEST = 20                      # number of test questions
MAX_NEW_TOKENS = 10                # enough for a short number + end-of-text
SEED = 1


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and platform.machine() == "arm64":
        return torch.device("mps")
    return torch.device("cpu")


def make_test_set(train_questions):
    # New questions with a different seed. We skip any question that is in
    # the training file, so the fine-tuned model has never seen them either.
    rng = random.Random(SEED)
    tests, seen = [], set(train_questions)
    while len(tests) < NUM_TEST:
        question, answer = make_question(rng)
        if question not in seen:
            seen.add(question)
            tests.append((f"Question: {question}\nAnswer:", answer))
    return tests


def build_prompt(shots, test_prompt):
    # Each shot is a solved example. Shots are separated by a blank line,
    # and the real question comes last, with its answer left empty.
    solved = [f"{ex['prompt']} {ex['answer']}" for ex in shots]
    return "\n\n".join(solved + [test_prompt])


def greedy_continue(lm, tokenizer, prompt):
    # Greedy decoding: always take the most likely token. No randomness,
    # so every run gives the same table.
    device = next(lm.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = ids.shape[1]
    stopped = False
    with torch.no_grad():
        for _ in range(MAX_NEW_TOKENS):
            next_id = lm(input_ids=ids).logits[0, -1].argmax().item()
            if next_id == tokenizer.eos_token_id:
                stopped = True
                break
            ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
    text = tokenizer.decode(ids[0, prompt_len:])
    return text, stopped, prompt_len


def first_line(text):
    # " 43\n\nQuestion: ..."  ->  "43"
    return text.strip().split("\n")[0].strip()


def main():
    device = pick_device()
    print(f"Loading {MODEL_ID} ...", end=" ", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=LOCAL_FILES_ONLY)
    lm = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=LOCAL_FILES_ONLY,
                                              dtype=torch.float32)
    if ADAPTER_FILE is not None:
        from lora import load_lora
        load_lora(lm, ADAPTER_FILE, MODEL_ID)
    lm.to(device).eval()
    print(f"done (device: {device}, adapter: {ADAPTER_FILE})")

    # The pool of examples for the prompt. We use the SAME shots for every
    # test question, so the only thing that changes is the number of shots.
    with open(DATA_FILE) as f:
        pool = [json.loads(line) for line in f]
    train_questions = [ex["prompt"].removeprefix("Question: ").removesuffix("\nAnswer:")
                       for ex in pool]
    tests = make_test_set(train_questions)

    results = []
    for k in SHOT_COUNTS:
        shots = pool[:k]
        n_correct, n_stopped, total_prompt_tokens = 0, 0, 0

        for i, (test_prompt, answer) in enumerate(tests):
            prompt = build_prompt(shots, test_prompt)
            text, stopped, prompt_len = greedy_continue(lm, tokenizer, prompt)

            n_correct += first_line(text) == answer
            n_stopped += stopped
            total_prompt_tokens += prompt_len

            # Show the first question in full, so students SEE what happens.
            if i == 0:
                print(f"\n=== {k} example(s) in the prompt ===")
                print(f"Last part of prompt: {test_prompt!r}")
                print(f"Model output:        {text!r}")
                print(f"Correct answer:      {answer!r}"
                      f"   stopped by itself: {'yes' if stopped else 'no'}")

        results.append((k, n_correct, n_stopped, total_prompt_tokens / len(tests)))

    # Summary table.
    n = len(tests)
    print(f"\nSummary over {n} test questions (adapter: {ADAPTER_FILE})")
    print(f"{'shots':>5}  {'accuracy':>9}  {'stopped':>8}  {'prompt tokens':>13}")
    print("-" * 42)
    for k, n_correct, n_stopped, avg_tokens in results:
        print(f"{k:>5}  {n_correct:>4}/{n:<4}  {n_stopped:>3}/{n:<4}  {avg_tokens:>13.0f}")


if __name__ == "__main__":
    main()
