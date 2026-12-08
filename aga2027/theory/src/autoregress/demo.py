# pip install "transformers>=4.37" torch accelerate
# Runs on CPU (about 1 GB download on first run).

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.disable_progress_bar()
hf_logging.set_verbosity_error()

# base models
MODEL = "Qwen/Qwen1.5-0.5B"
#MODEL = "HuggingFaceTB/SmolLM-135M"

LOCAL_FILES_ONLY = True  # set to False to download the model from HuggingFace

tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=LOCAL_FILES_ONLY)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,
                                             local_files_only=LOCAL_FILES_ONLY)
CONTEXT_LENGTH = 1024
eot_id = tok.convert_tokens_to_ids("<|endoftext|>")

# prompt = "The capital of Karnataka is"
x = "The capital of Karnataka is"
y = "" # the generated sequence

print(f"Model={MODEL}, context length={CONTEXT_LENGTH}, prompt={x!r}")
for t in range(CONTEXT_LENGTH):
    # encode the updated prompt
    ids = tok(x + y, return_tensors="pt")
    # obtain logits for the last position
    with torch.no_grad():
        logits = model(**ids).logits[0, -1]
    probs = torch.softmax(logits, dim=-1)
    TOP_K = 3  # count of next tokens to predict
    # get the top K next tokens and their probabilities
    top_k_probs, top_k_indices = torch.topk(probs, k=TOP_K, dim=-1)
    if eot_id in top_k_indices:
        print(f"\nend-of-text after producing {t} tokens.")
        break
    # decode the most probable next token and append it to the generated sequence
    y = y + tok.decode(top_k_indices[0])
    print('.', end='', flush=True)

print(f"Response={x+y!r}")


"""
#print(f"\nprompt={prompt!r}")
#print(f"\nLogits shape: {logits.shape=}")  # shape of logits
#print(f"\nLogits values: {logits[:5]}")  # show first 5 logits

# line 33 (above)
#print(f"\nTop {K} next tokens after: '{prompt}'")
#for p, i in zip(top.values, top.indices):
#    print(f"  {tok.decode(i)!r:15}  {p.item():.3f}")


"""
