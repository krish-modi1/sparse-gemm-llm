import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader


class WikiTextDataset(Dataset):
    def __init__(self, tokenizer, split="train", block_size=128):
        raw_dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)

        full_text = "\n\n".join(
            item["text"] for item in raw_dataset if item["text"].strip()
        )

        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        token_ids = tokenizer(
            full_text,
            return_tensors="pt",
            add_special_tokens=False,
        )["input_ids"][0]

        n_chunks = len(token_ids) // block_size
        self.input_ids = token_ids[: n_chunks * block_size].view(n_chunks, block_size)
        self.attention_mask = torch.ones_like(self.input_ids)
        self.labels = self.input_ids.clone()

    def __len__(self):
        return self.input_ids.shape[0]

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def get_wikitext_loader(
    tokenizer,
    split="train",
    batch_size=8,
    block_size=128,
    shuffle=True,
    num_workers=0,
):
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = WikiTextDataset(
        tokenizer=tokenizer,
        split=split,
        block_size=block_size,
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )


def get_wikitext_calibration_loader(
    tokenizer,
    batch_size=8,
    block_size=128,
    num_workers=0,
):
    return get_wikitext_loader(
        tokenizer=tokenizer,
        split="train",
        batch_size=batch_size,
        block_size=block_size,
        shuffle=True,
        num_workers=num_workers,
    )


def get_wikitext_eval_loader(
    tokenizer,
    batch_size=4,
    block_size=128,
    num_workers=0,
):
    return get_wikitext_loader(
        tokenizer=tokenizer,
        split="test",
        batch_size=batch_size,
        block_size=block_size,
        shuffle=False,
        num_workers=num_workers,
    )