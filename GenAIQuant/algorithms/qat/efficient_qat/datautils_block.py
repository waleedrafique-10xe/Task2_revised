import os
import random

import torch
from datasets import Dataset, DatasetDict
from torch.utils.data import Dataset

from ....utils.dataset_utils import DatasetProvider


def _resolve_text_column(split: Dataset) -> str:
    """
    Pick the column that holds raw text. Prefer common names and fall back to the first string column.
    """

    preferred_columns = ("text", "content")
    for column in preferred_columns:
        if column in split.column_names:
            return column
    for name, feature in split.features.items():
        if getattr(feature, "dtype", None) in ("string", "large_string"):
            return name
    return split.column_names[0]


def _prepare_train_val_splits(
    dataset: Dataset | DatasetDict, seed: int = 0
) -> tuple[Dataset, Dataset]:
    """
    Return (train_split, val_split) no matter what the original dataset layout is.
    - If the dataset already has train + validation/test splits, use them.
    - If only a single split exists, create a deterministic split.
    """

    if isinstance(dataset, DatasetDict):
        train_split = dataset.get("train") or next(iter(dataset.values()))
        val_split = dataset.get("validation") or dataset.get("test")
        if val_split is None:
            split = train_split.train_test_split(test_size=0.1, seed=seed)
            train_split, val_split = split["train"], split["test"]
    elif isinstance(dataset, Dataset):
        if len(dataset) > 1:
            split = dataset.train_test_split(test_size=0.1, seed=seed)
            train_split, val_split = split["train"], split["test"]
        else:
            train_split = val_split = dataset
    else:
        raise TypeError(f"Unsupported dataset type: {type(dataset)}")

    return train_split, val_split


def _concat_until_tokens(
    split: Dataset,
    text_column: str,
    tokenizer,
    target_tokens: int,
) -> str:
    """
    Accumulate examples until at least `target_tokens` tokens are reached.
    Avoids concatenating an entire massive dataset like RedPajama.
    """
    pieces = []
    token_budget = 0
    for row in split:
        text = str(row[text_column])
        pieces.append(text)
        token_budget += len(
            tokenizer.encode(text, add_special_tokens=False)
        )
        if token_budget >= target_tokens:
            break
    if not pieces:
        raise ValueError("Dataset split is empty; cannot build calibration corpus.")
    return "\n\n".join(pieces)


def get_dataset(
    tokenizer,
    dataset_name: str = "wikitext",
    train_size: int = 128,
    val_size: int = 32,
    seed: int = 0,
    seqlen: int = 2048,
    test_only: bool = False,
):
    dataset = DatasetProvider()
    dataset_ = dataset.get(name_or_path=dataset_name)
    train_data, val_data = _prepare_train_val_splits(dataset_, seed=seed)
    text_column = _resolve_text_column(train_data)
    target_val_tokens = max(1, val_size) * seqlen
    val_corpus = _concat_until_tokens(
        val_data, text_column, tokenizer=tokenizer, target_tokens=target_val_tokens
    )
    test_text = tokenizer(val_corpus, return_tensors="pt")
    if test_only:
        return test_text

    target_train_tokens = max(1, train_size + val_size) * seqlen
    train_corpus = _concat_until_tokens(
        train_data,
        text_column,
        tokenizer=tokenizer,
        target_tokens=target_train_tokens,
    )
    train_text = tokenizer(train_corpus, return_tensors="pt")

    if train_text.input_ids.shape[1] <= seqlen + 1:
        raise ValueError(
            f"Calibration corpus is too small for seqlen={seqlen}. "
            "Provide a larger dataset or reduce `training_seqlen`."
        )

    random.seed(seed)
    train_loader = []
    validation_loader = []

    val_sample_ratio = (
        0.9  # sample train from [0:0.9] and val from [0.9:1.0] to avoid overlap
    )
    for _ in range(train_size):
        i = random.randint(
            0, int(train_text.input_ids.shape[1] * val_sample_ratio) - seqlen - 1
        )
        j = i + seqlen
        inp = train_text.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        train_loader.append((inp, tar))
    valloader = []
    for _ in range(val_size):
        i = random.randint(
            int(train_text.input_ids.shape[1] * val_sample_ratio) - seqlen - 1,
            train_text.input_ids.shape[1] - seqlen - 1,
        )
        j = i + seqlen
        inp = train_text.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        validation_loader.append((inp, tar))
    return train_loader, validation_loader


class BlockTrainDataset(Dataset):
    """
    Dataset used to store intermediate hidden states for block-wise quantization.

    This dataset is designed to collect and serve the input/output activations
    at specific layers (typically block-level inputs) during quantization-aware training (QAT).

    It supports two modes:
    1. In-memory mode (default): stores tensors in RAM as a pre-allocated torch.Tensor
    2. Offload-to-disk mode: saves and loads each sample tensor as a separate .pt file on disk

    Args:
        size (int): Total number of samples (should be divisible by batch_size).
        seqlen (int): Sequence length (tokens per sample).
        hidden_size (int): Feature size (e.g., model's hidden dimension).
        batch_size (int): Batch size for training.
        dtype (torch.dtype): Data type (e.g., torch.float16).
        cache_path (str): Directory to store cached .pt files (used if off_load_to_disk=True).
        off_load_to_disk (bool): Whether to use disk-based storage (reduces RAM usage).
    """

    def __init__(
        self,
        size: int,
        seqlen: int,
        hidden_size: int,
        batch_size: int,
        dtype: torch.dtype,
        cache_path: str = "./cache/block_training_data",
        off_load_to_disk: bool = False,
    ):
        self.size = size
        self.seqlen = seqlen
        self.hidden_size = hidden_size
        self.dtype = dtype
        self.cache_path = cache_path
        self.off_load_to_disk = off_load_to_disk
        self.batch_size = batch_size
        # Ensure dataset can be cleanly divided into batches
        assert size % batch_size == 0

        self._capacity_batches = size // self.batch_size
        self._active_batches = self._capacity_batches

        if self.off_load_to_disk:
            # Disk-based: Create directory and initialize tensors
            if not os.path.exists(self.cache_path):
                os.makedirs(self.cache_path)
                self._initialize_data_on_disk()
        else:
            # Memory-based: Pre-allocate tensor storage in memory
            self.data = torch.zeros(
                (
                    self._capacity_batches,
                    self.batch_size,
                    self.seqlen,
                    self.hidden_size,
                ),
                dtype=self.dtype,
            )

    def set_active_batches(self, num_batches: int):
        """
        Limit how many batches are considered valid for iteration.

        Args:
            num_batches (int): Number of batches (<= capacity) to keep active.
        """
        if num_batches < 0 or num_batches > self._capacity_batches:
            raise ValueError("num_batches is out of range for BlockTrainDataset")
        self._active_batches = num_batches

    def _initialize_data_on_disk(self):
        """
        Initializes empty tensors on disk for each batch index.
        Creates one `.pt` file per batch.
        """
        for idx in range(self.size // self.batch_size):
            tensor = torch.zeros(
                (self.batch_size, self.seqlen, self.hidden_size), dtype=self.dtype
            )
            filepath = self._get_file_path(idx)
            torch.save(tensor, filepath)

    def _get_file_path(self, idx):
        """
        Returns the file path for storing the `idx`-th batch on disk.

        Args:
            idx (int): Batch index.

        Returns:
            str: Full path to corresponding .pt file.
        """
        return os.path.join(self.cache_path, f"data_{idx}.pt")

    def __len__(self):
        """
        Total number of batches in this dataset.
        """
        return self._active_batches

    def __getitem__(self, idx):
        """
        Loads a batch tensor by index.

        Args:
            idx (int): Batch index (0 <= idx < len(self))

        Returns:
            Tensor: Shape (batch_size, seqlen, hidden_size)
        """
        if idx >= self._active_batches:
            raise IndexError("Index out of range")
        if self.off_load_to_disk:
            # Load from disk
            filepath = self._get_file_path(idx)
            tensor = torch.load(filepath)
        else:
            # Load from memory
            tensor = self.data[idx]
        return tensor

    def update_data(self, idx, new_data):
        """
        Updates the stored tensor at a given index with new data.

        Args:
            idx (int): Batch index to update.
            new_data (Tensor): New tensor to store (shape must match).
        """
        if idx >= self._capacity_batches:
            raise IndexError("Index out of range")
        if new_data.shape[-2] != self.seqlen:
            if new_data.shape[-2] > self.seqlen:
                new_data = new_data[..., : self.seqlen, :]
            else:
                pad_size = list(new_data.shape)
                pad_size[-2] = self.seqlen - new_data.shape[-2]
                pad_tensor = torch.zeros(
                    pad_size,
                    dtype=new_data.dtype,
                    device=new_data.device,
                )
                new_data = torch.cat([new_data, pad_tensor], dim=-2)

        if self.off_load_to_disk:
            filepath = self._get_file_path(idx)
            torch.save(new_data.to(self.dtype).cpu(), filepath)
        else:
            self.data[idx] = new_data.to(self.dtype).cpu()
