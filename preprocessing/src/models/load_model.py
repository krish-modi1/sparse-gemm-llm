import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoImageProcessor,
    AutoModelForImageClassification,
)


def load_model(model_name):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if model_name == "gpt2":
        name = "gpt2"

        tokenizer = AutoTokenizer.from_pretrained(name)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(name)
        model.to(device)
        model.eval()

        return model, tokenizer, device

    elif model_name == "tinyllama":
        name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

        tokenizer = AutoTokenizer.from_pretrained(name)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(
            name,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto" if device == "cuda" else None,
        )

        model.eval()

        return model, tokenizer, device

    elif model_name == "vit":
        name = "google/vit-base-patch16-224"

        processor = AutoImageProcessor.from_pretrained(name)

        model = AutoModelForImageClassification.from_pretrained(
            name,
            num_labels=100,
            ignore_mismatched_sizes=True,
        )

        model.to(device)
        model.eval()

        return model, processor, device

    else:
        raise ValueError(f"Unknown model: {model_name}")