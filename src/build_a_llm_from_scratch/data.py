"""Training data: raw text -> batches of (input, target) token IDs.

The model learns to predict the next token, so the target is the input
shifted by one position:
    x = [40, 367, 2885, 1464]
    y = [367, 2885, 1464, 1807]
One row holds max_length predictions: 40 -> 367, [40, 367] -> 2885, ...

stride = how far the window moves between rows. stride == max_length gives
no overlap and no skipped tokens.
"""

import urllib.request
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from .tokenizer import get_tokenizer

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_the_verdict() -> str:
    """The short story used for training throughout the book (cached in data/)."""
    path = DATA_DIR / "the-verdict.txt"
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        url = (
            "https://raw.githubusercontent.com/rasbt/LLMs-from-scratch/main/"
            "ch02/01_main-chapter-code/the-verdict.txt"
        )
        urllib.request.urlretrieve(url, path)
    return path.read_text(encoding="utf-8")


class GPTDataset(Dataset):
    """Sliding window over the token IDs of one long text."""

    def __init__(self, text: str, tokenizer, max_length: int, stride: int):
        ids = tokenizer.encode(text, allowed_special={"<|endoftext|>"})
        self.inputs, self.targets = [], []
        for i in range(0, len(ids) - max_length, stride):
            self.inputs.append(torch.tensor(ids[i : i + max_length]))
            self.targets.append(torch.tensor(ids[i + 1 : i + max_length + 1]))

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return self.inputs[idx], self.targets[idx]


def create_dataloader(
    text: str,
    batch_size: int = 4,
    max_length: int = 256,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,  # drop a short last batch (it causes loss spikes)
) -> DataLoader:
    """Batches of (inputs, targets), each shaped (batch_size, max_length)."""
    dataset = GPTDataset(text, get_tokenizer(), max_length, stride)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)
