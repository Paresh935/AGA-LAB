"""
How a language model picks its next token:

    logits z  ->  softmax(z / T)  ->  top-k / top-p filter  ->  random sample

Model: Qwen/Qwen3.5-4B-Base (the pre-trained base model, not the chat model).
The prompt is plain text, so the model simply continues it.

Usage:
    python next_token_sampler.py
"""

import platform

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()


# -----------------------------------------------------------------------------
# Demo settings
# -----------------------------------------------------------------------------

MODEL_ID = "Qwen/Qwen3.5-4B-Base"

# Fine-tuning demo: set the LoRA adapter file made by finetune_lora.py.
# It must use the SAME model the adapter was trained on.
# None = plain base model.
ADAPTER_FILE = None
# MODEL_ID = "Qwen/Qwen3-0.6B-Base"
# ADAPTER_FILE = "lora_adapter.pt"

PROMPT = "2.1**3.7 * 17.35"              # = 270.09147
# PROMPT = "2.1 + 3.55 * 10.20"          # = 38.31
# PROMPT = "The capital of Karnataka is"
# PROMPT = "Question: What is 17 + 26?\nAnswer: 43"   # what comes after the answer?

TEMPERATURE = 0.5             # > 0. Below 1 = sharper, above 1 = flatter.
TOP_K = 5                     # 0 = no top-k filtering.
TOP_P = 1.0                   # 1.0 = no top-p filtering.
SHOW_ROWS = 10                # rows in the probability table.
NUM_SAMPLES = 100             # draws from the filtered distribution (cheap: no model call).
GENERATE_TOKENS = 20          # 0 = stop after the next-token step.
COMPARE_TEMPERATURES = False  # True = also show T = 0.5, 1.0, 2.0 side by side.
SEED = 127                    # None = different result on each run.


# -----------------------------------------------------------------------------
# Model helpers
# -----------------------------------------------------------------------------

def pick_device():
    # "mps" is the Apple GPU. We use it only on Apple Silicon: on Intel Macs,
    # MPS cannot hold one tensor bigger than about 2 GB, and this model's
    # embedding table (248320 x 2560 float32 numbers) is 2.37 GB.
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available() and platform.machine() == "arm64":
        return torch.device("mps")
    return torch.device("cpu")


def token_text(tokenizer, token_id):
    # repr() adds quotes, so a leading space is visible:
    # ' Bengaluru' (with space) versus 'Bengaluru' (without space).
    return repr(tokenizer.decode([token_id]))


def get_next_token_logits(lm, input_ids, vocab_size):
    # One forward pass gives logits for EVERY position of the input.
    # Only the last position predicts the next token, so we keep that row.
    # (lm(...) does not generate text by itself; it only scores.)
    with torch.no_grad():
        logits = lm(input_ids=input_ids).logits   # [batch, seq_len, padded_vocab]
    z = logits[0, -1, :].float().cpu()            # [padded_vocab]

    # The output layer is padded to a round size. The extra ids are not real
    # tokens, so we give them logit -inf (probability 0).
    z[vocab_size:] = float("-inf")
    return z


# -----------------------------------------------------------------------------
# Sampling maths, written by hand
# -----------------------------------------------------------------------------

def softmax_with_temperature(z, temperature):
    #     p_i = exp(z_i / T) / sum_j exp(z_j / T)
    assert temperature > 0, "temperature must be positive"
    scaled = z / temperature

    # Subtracting the max does not change the answer (it cancels in the
    # division), but it stops exp() from overflowing to infinity.
    scaled = scaled - scaled.max()

    exps = torch.exp(scaled)          # exp(-inf) = 0, so masked tokens get p = 0
    return exps / exps.sum()


def apply_top_k(logits, k):
    # Keep exactly the k tokens with the highest logits; the rest get -inf.
    if k <= 0 or k >= logits.shape[0]:
        return logits
    keep = torch.zeros_like(logits, dtype=torch.bool)
    keep[torch.topk(logits, k).indices] = True
    return logits.masked_fill(~keep, float("-inf"))


def apply_top_p(logits, top_p):
    # Nucleus sampling: keep the smallest set of top tokens whose
    # probabilities add up to at least top_p. The long tail is dropped,
    # so the number of kept tokens depends on how sure the model is.
    if top_p >= 1.0:
        return logits

    probs = softmax_with_temperature(logits, 1.0)
    sorted_probs, sorted_ids = torch.sort(probs, descending=True)
    cumulative = torch.cumsum(sorted_probs, dim=0)

    # (cumulative - own prob) = total of the tokens BEFORE this one.
    # If those already reach top_p, this token is not needed.
    # The first token always has 0 before it, so it is never removed.
    remove_sorted = (cumulative - sorted_probs) >= top_p

    remove = torch.zeros_like(remove_sorted)
    remove[sorted_ids] = remove_sorted        # back to vocabulary order
    return logits.masked_fill(remove, float("-inf"))


def filtered_probabilities(z, temperature, top_k, top_p):
    # The usual order:
    #   1. divide by temperature
    #   2. top-k mask
    #   3. top-p mask
    #   4. softmax again, so the kept tokens add up to 1
    scaled = z / temperature
    scaled = apply_top_k(scaled, top_k)
    scaled = apply_top_p(scaled, top_p)
    return softmax_with_temperature(scaled, 1.0)


def sample_once(p):
    # torch.multinomial picks index i with probability p[i].
    return torch.multinomial(p, num_samples=1).item()


# -----------------------------------------------------------------------------
# Printing
# -----------------------------------------------------------------------------

def print_probability_table(tokenizer, z, p, p_filtered, num_rows):
    # Tokens ranked by p. Temperature does not change this order, and
    # top-k / top-p only cut it off, so one table shows all three columns.
    top_ids = torch.topk(p, num_rows).indices
    print(f"{'rank':>4}  {'token':<20} {'id':>7}  {'logit':>8}  {'p':>8}  {'p filtered':>10}")
    print("-" * 64)
    for rank, tid in enumerate(top_ids.tolist(), start=1):
        print(f"{rank:>4}  {token_text(tokenizer, tid):<20} {tid:>7}  "
              f"{z[tid].item():>8.3f}  {p[tid].item():>8.4f}  {p_filtered[tid].item():>10.4f}")


def print_sample_counts(tokenizer, sampled_ids, p):
    counts = {}
    for tid in sampled_ids:
        counts[tid] = counts.get(tid, 0) + 1

    n = len(sampled_ids)
    print(f"{'token':<20} {'count':>6}  {'observed':>9}  {'model p':>8}")
    print("-" * 48)
    for tid, count in sorted(counts.items(), key=lambda item: -item[1]):
        print(f"{token_text(tokenizer, tid):<20} {count:>6}  "
              f"{count / n:>9.3f}  {p[tid].item():>8.4f}")
    print("(With more samples, 'observed' gets closer to 'model p'.)")


def compare_temperatures(tokenizer, z, temperatures, num_rows=5):
    # Same logits, different T. Small T pushes the top probability
    # towards 1; large T spreads the probability around.
    columns = [torch.topk(softmax_with_temperature(z, t), num_rows) for t in temperatures]

    header = "rank" + "".join(f"   {'T = ' + str(t):<16} {'p':>7}" for t in temperatures)
    print(header)
    print("-" * len(header))
    for rank in range(num_rows):
        line = f"{rank + 1:>4}"
        for top in columns:
            tid = top.indices[rank].item()
            line += f"   {token_text(tokenizer, tid):<16} {top.values[rank].item():>7.4f}"
        print(line)


# -----------------------------------------------------------------------------
# Generation loop
# -----------------------------------------------------------------------------

def generate_continuation(lm, tokenizer, input_ids, vocab_size):
    # Each step: forward pass -> filtered probabilities -> sample one token
    # -> append it to the input -> repeat. That is all "generation" is.
    # (Real systems keep a KV cache so old positions are not recomputed;
    #  we skip it to keep the code simple.)
    print(f"{'step':>4}  {'chosen token':<20} {'p':>8}")
    print("-" * 36)
    for step in range(1, GENERATE_TOKENS + 1):
        z = get_next_token_logits(lm, input_ids, vocab_size)
        p = filtered_probabilities(z, TEMPERATURE, TOP_K, TOP_P)
        next_id = sample_once(p)
        print(f"{step:>4}  {token_text(tokenizer, next_id):<20} {p[next_id].item():>8.4f}")

        if next_id == tokenizer.eos_token_id:
            print("(End-of-text token chosen, stopping.)")
            break

        next_token = torch.tensor([[next_id]], device=input_ids.device)
        input_ids = torch.cat([input_ids, next_token], dim=1)

    print("\nFull text:")
    print(tokenizer.decode(input_ids[0]))


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    assert TEMPERATURE > 0, "TEMPERATURE must be positive"
    assert TOP_K >= 0, "TOP_K must be 0 or more"
    assert 0.0 < TOP_P <= 1.0, "TOP_P must be in (0, 1]"

    if SEED is not None:
        torch.manual_seed(SEED)

    print(f"Loading {MODEL_ID} ...", end=" ", flush=True)
    device = pick_device()
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)
    lm = AutoModelForCausalLM.from_pretrained(MODEL_ID, local_files_only=True,
                                              dtype=torch.float32)
    if ADAPTER_FILE is not None:
        from lora import load_lora      # lora.py from the fine-tuning demo
        load_lora(lm, ADAPTER_FILE, MODEL_ID)
    lm.to(device).eval()
    vocab_size = len(tokenizer)
    print(f"done (device: {device}, adapter: {ADAPTER_FILE})")

    # Step 1: text -> tokens.
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to(device)
    ids = input_ids[0].tolist()
    print(f"\nPrompt:    {PROMPT!r}")
    print(f"Tokens:    {[tokenizer.decode([i]) for i in ids]}")
    print(f"Token ids: {ids}")

    # Step 2: one forward pass -> logits (raw scores, not probabilities).
    z = get_next_token_logits(lm, input_ids, vocab_size)
    print(f"\nLogits: one score per token, {vocab_size} tokens "
          f"(output layer padded to {z.shape[0]})")

    # Step 3: softmax with temperature.  Step 4: top-k / top-p filtering.
    p = softmax_with_temperature(z, TEMPERATURE)
    p_filtered = filtered_probabilities(z, TEMPERATURE, TOP_K, TOP_P)
    num_kept = int((p_filtered > 0).sum().item())

    print(f"\np = softmax(z / {TEMPERATURE});  p filtered = after top-k = {TOP_K}, "
          f"top-p = {TOP_P}  ({num_kept} tokens kept, renormalised)")
    print_probability_table(tokenizer, z, p, p_filtered, SHOW_ROWS)

    # Step 5: sample.
    print(f"\nSampling {NUM_SAMPLES} times from the filtered distribution:")
    sampled = [sample_once(p_filtered) for _ in range(NUM_SAMPLES)]
    print_sample_counts(tokenizer, sampled, p_filtered)

    if COMPARE_TEMPERATURES:
        print("\nSame logits, different temperatures:")
        compare_temperatures(tokenizer, z, [0.5, 1.0, 2.0])

    if GENERATE_TOKENS > 0:
        print(f"\nGenerating {GENERATE_TOKENS} tokens, one at a time:")
        generate_continuation(lm, tokenizer, input_ids, vocab_size)


if __name__ == "__main__":
    main()