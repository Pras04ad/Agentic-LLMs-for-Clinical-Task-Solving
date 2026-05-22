# utils/model_loader.py

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

def load_local_llm():

    model_name = "mistralai/Mistral-7B-Instruct-v0.1"

    # your HF token
    token = os.getenv("HF_TOKEN")

    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        token=token
    )
    tokenizer.pad_token = tokenizer.eos_token

    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map="auto",
        dtype=torch.float16,
        token=token
    )
    print("Model device:", next(model.parameters()).device)

    return model, tokenizer