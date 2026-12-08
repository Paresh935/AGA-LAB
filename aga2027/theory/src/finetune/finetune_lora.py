"""
Fine-tune a small Qwen base model with LoRA, using a hand-written training loop.

Steps:
    1. Load the base model and the tokenizer.
    2. Show how the base model answers a few test questions  (BEFORE).
    3. Add LoRA layers (lora.py). Freeze everything else.
    4. Train: forward pass -> loss -> backward pass -> optimizer step.
    5. Show how the model answers the same questions          (AFTER).
    6. Save only the LoRA weights to lora_adapter.pt.

Run make_dataset.py first, to create qa_train.jsonl.

Usage:
    python finetune_lora.py
"""

import json
import platform
import random
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from lora import add_lora, lora_parameters, save_lora

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()


MODEL_ID = "Qwen/Qwen3-0.6B-Base"   # small, so training takes a minute or two
LOCAL_FILES_ONLY = False            # False = download the model the first time

DATA_FILE = "qa_train.jsonl"
ADAPTER_FILE = "lora_adapter.pt"

# LoRA settings.
LORA_TARGETS = ("q_proj", "v_proj")  # attention projections that get LoRA
LORA_R = 8                           # rank: size of the "squeeze"
LORA_ALPHA = 16                      # update strength = alpha / r = 2

# Training settings.
EPOCHS = 2                 # one epoch = one pass over all examples
BATCH_SIZE = 8             # examples per optimizer step
LEARNING_RATE = 5e-4       # LoRA can use a larger rate than full fine-tuning
PRINT_EVERY = 10           # print the loss every N steps
SEED = 0

# Never in the training data (see make_dataset.py).
TEST_PROMPTS = [
    "Question: What is 17 + 26?\nAnswer:",
    "Question: What is 81 - 39?\nAnswer:",
    "Question: What is 12 * 7?\nAnswer:",
]


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and platform.machine() == "arm64":
        return torch.device("mps")
    return torch.device("cpu")


def greedy_continue(lm, tokenizer, prompt, max_new_tokens=20):
    # Greedy decoding: always pick the most likely token (no sampling),
    # so BEFORE and AFTER are easy to compare.
    device = next(lm.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    prompt_len = ids.shape[1]
    stopped = False
    with torch.no_grad():
        for _ in range(max_new_tokens):
            next_id = lm(input_ids=ids).logits[0, -1].argmax().item()
            if next_id == tokenizer.eos_token_id:
                stopped = True
                break
            ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
    new_text = tokenizer.decode(ids[0, prompt_len:])   # only the new tokens
    return new_text, stopped


def show_answers(lm, tokenizer, title):
    print(f"\n{title}")
    print("-" * 60)
    for prompt in TEST_PROMPTS:
        text, stopped = greedy_continue(lm, tokenizer, prompt)
        end = "  [stopped: end-of-text]" if stopped else "  [still going...]"
        print(f"{prompt!r}\n    -> {text!r}{end}")


def tokenize_example(tokenizer, example):
    """
    Turn one example into input ids and labels.
        input:  Question: What is 23 + 45?\nAnswer:  68  <eos>
        labels: -100 -100 ...      -100    -100      68  <eos>

    -100 means "do not compute loss here". So the model is trained
    ONLY on the answer and the end-of-text token. It is not trained
    to write questions, only to answer them and then stop.
    """
    prompt_ids = tokenizer(example["prompt"]).input_ids
    # Leading space: the answer comes after "Answer:" with a space.
    answer_ids = tokenizer(" " + example["answer"]).input_ids + [tokenizer.eos_token_id]

    input_ids = prompt_ids + answer_ids
    labels = [-100] * len(prompt_ids) + answer_ids
    return input_ids, labels


def make_batch(items, pad_id, device):
    """
    Examples have different lengths. We pad them on the right to the
    same length, so they fit in one tensor.
    - attention_mask = 0 on padding, so the model ignores those positions.
    - labels = -100 on padding, so they do not count in the loss.
    """
    max_len = max(len(ids) for ids, _ in items)
    input_ids, labels, mask = [], [], []
    for ids, labs in items:
        n_pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * n_pad)
        labels.append(labs + [-100] * n_pad)
        mask.append([1] * len(ids) + [0] * n_pad)
    return (torch.tensor(input_ids, device=device),
            torch.tensor(labels, device=device),
            torch.tensor(mask, device=device))


def compute_loss(logits, labels):
    """
    Next-token prediction loss, written out.
    The logits at position t predict the token at position t + 1.
    So we drop the last logit and the first label, and line them up:
        logits[:, :-1]  predicts  labels[:, 1:]

    cross_entropy = -log p(correct token), averaged over all positions
    where the label is not -100.
    """
    vocab = logits.shape[-1]
    pred = logits[:, :-1, :].reshape(-1, vocab)   # [batch * (len-1), vocab]
    target = labels[:, 1:].reshape(-1)            # [batch * (len-1)]
    return F.cross_entropy(pred.float(), target, ignore_index=-100)


def main():
    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    device = pick_device()

    # 1. Load model and tokenizer.
    print(f"Loading {MODEL_ID} ...", end=" ", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=LOCAL_FILES_ONLY)
    lm = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=LOCAL_FILES_ONLY,
                                              dtype=torch.float32)
    lm.to(device)
    print(f"done (device: {device})")

    # Load the training data.
    with open(DATA_FILE) as f:
        examples = [json.loads(line) for line in f]
    data = [tokenize_example(tokenizer, ex) for ex in examples]
    print(f"Training examples: {len(data)}")

    # 2. BEFORE training.
    lm.eval()
    show_answers(lm, tokenizer, "BEFORE fine-tuning (base model)")

    # 3. Add LoRA.
    num_layers = add_lora(lm, LORA_TARGETS, LORA_R, LORA_ALPHA)
    trainable = sum(p.numel() for p in lora_parameters(lm).values())
    total = sum(p.numel() for p in lm.parameters())
    print(f"\nLoRA added to {num_layers} layers {LORA_TARGETS}")
    print(f"Trainable parameters: {trainable:,} of {total:,} "
          f"({100 * trainable / total:.2f}%)")

    # The optimizer only sees A and B. The base weights never change.
    optimizer = torch.optim.AdamW(lora_parameters(lm).values(), lr=LEARNING_RATE)

    # 4. Training loop.
    steps_per_epoch = len(data) // BATCH_SIZE
    print(f"\nTraining: {EPOCHS} epochs x {steps_per_epoch} steps, batch size {BATCH_SIZE}")
    lm.train()
    step = 0
    start = time.time()
    for epoch in range(1, EPOCHS + 1):
        rng.shuffle(data)                               # new order each epoch
        for i in range(steps_per_epoch):
            batch = data[i * BATCH_SIZE:(i + 1) * BATCH_SIZE]
            input_ids, labels, mask = make_batch(batch, tokenizer.eos_token_id, device)

            logits = lm(input_ids=input_ids, attention_mask=mask).logits  # forward
            loss = compute_loss(logits, labels)

            optimizer.zero_grad()      # clear old gradients
            loss.backward()            # gradients for A and B only
            optimizer.step()           # update A and B

            step += 1
            if step % PRINT_EVERY == 0 or step == 1:
                print(f"  epoch {epoch}  step {step:>4}  loss {loss.item():.4f}  "
                      f"({time.time() - start:.0f} s)")

    # 5. AFTER training.
    lm.eval()
    show_answers(lm, tokenizer, "AFTER fine-tuning (base model + LoRA)")

    # 6. Save only the LoRA weights.
    save_lora(lm, ADAPTER_FILE, MODEL_ID, LORA_TARGETS, LORA_R, LORA_ALPHA)
    print(f"\nSaved LoRA adapter to {ADAPTER_FILE} "
          f"({trainable * 4 / 1e6:.1f} MB in float32)")


if __name__ == "__main__":
    main()