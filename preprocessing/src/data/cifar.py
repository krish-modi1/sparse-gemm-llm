import torch
from datasets import load_dataset
from torch.utils.data import DataLoader


def get_cifar100_loader(
    processor,
    split="train",
    batch_size=32,
    shuffle=True,
    num_workers=2,
):
    dataset = load_dataset("cifar100", split=split)

    def transform(example):
        image = example["img"]
        label = example["fine_label"]

        inputs = processor(image, return_tensors="pt")

        return {
            "pixel_values": inputs["pixel_values"].squeeze(0),
            "labels": torch.tensor(label, dtype=torch.long),
        }

    dataset = dataset.with_transform(transform)

    def collate_fn(batch):
        pixel_values = torch.stack([item["pixel_values"] for item in batch])
        labels = torch.stack([item["labels"] for item in batch])

        return {
            "pixel_values": pixel_values,
            "labels": labels,
        }

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
    )


def get_cifar100_calibration_loader(
    processor,
    batch_size=32,
    num_workers=2,
):
    return get_cifar100_loader(
        processor=processor,
        split="train",
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )