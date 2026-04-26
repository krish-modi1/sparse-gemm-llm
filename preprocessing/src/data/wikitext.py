import torch
from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader


class WikiTextDataset(Dataset):
    def __init__(self, tokenizer, split="train", block_size=128):
        raw_dataset = load_dataset(
            "wikitext",
            "wikitext-2-raw-v1",
            split=split,
        )

        texts = [
            item["text"]
            for item in raw_dataset
            if len(item["text"].strip()) > 0
        ]

        tokenized = tokenizer(
            texts,
            truncation=True,
            padding="max_length",
            max_length=block_size,
            return_tensors="pt",
        )

        self.input_ids = tokenized["input_ids"]
        self.attention_mask = tokenized["attention_mask"]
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