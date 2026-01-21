from __future__ import annotations

import random
import tarfile
from io import BytesIO
from typing import Iterable, Sequence
from urllib.error import URLError
from urllib.request import urlopen

import torch
from datasets import Dataset, load_dataset
from huggingface_hub import hf_hub_download
from PIL import Image
from transformers import ProcessorMixin

from GenAIQuant.logger import logger


def get_vl_dataset(
    processor: ProcessorMixin,
    dataset_name: str,
    train_size: int,
    val_size: int,
    seed: int = 0,
    train_split: str = "train",
    val_split: str = "validation",
    max_length: int | None = None,
) -> tuple[
    list[tuple[dict[str, torch.Tensor], None]],
    list[tuple[dict[str, torch.Tensor], None]],
]:
    """Prepare multimodal calibration data for vision-language models."""

    if dataset_name == "AIMClab-RUC/COCO-CN":
        loader = _CocoCnDataset(processor=processor, max_length=max_length)
        train_batch = loader.prepare_split(
            split=train_split,
            requested_size=train_size,
            seed=seed,
        )
        val_batch = loader.prepare_split(
            split=val_split,
            requested_size=val_size,
            seed=seed,
        )
        return train_batch, val_batch

    train_dataset = _load_split(dataset_name, train_split)
    val_dataset = _load_split(dataset_name, val_split)

    rng = random.Random(seed)
    train_samples = _sample_examples(train_dataset, train_size, rng)
    val_samples = _sample_examples(val_dataset, val_size, rng)

    train_batch = _process_examples(processor, train_samples, train_size, max_length)
    val_batch = _process_examples(processor, val_samples, val_size, max_length)

    return train_batch, val_batch


def iter_vl_dataset(
    processor: ProcessorMixin,
    dataset_name: str,
    train_size: int,
    val_size: int,
    seed: int = 0,
    train_split: str = "train",
    val_split: str = "validation",
    max_length: int | None = None,
) -> tuple[
    Iterable[tuple[dict[str, torch.Tensor], None]],
    Iterable[tuple[dict[str, torch.Tensor], None]],
]:

    if dataset_name == "AIMClab-RUC/COCO-CN":
        loader = _CocoCnDataset(processor=processor, max_length=max_length)

        def train_iter():
            yield from loader.iter_split(
                split=train_split,
                requested_size=train_size,
                seed=seed,
            )

        def val_iter():
            yield from loader.iter_split(
                split=val_split,
                requested_size=val_size,
                seed=seed,
            )

        return train_iter(), val_iter()

    train_dataset = _load_split(dataset_name, train_split)
    val_dataset = _load_split(dataset_name, val_split)

    def _make_iter(dataset: Dataset, requested_size: int):
        rng = random.Random(seed)
        if requested_size >= len(dataset):
            indices = list(range(len(dataset)))
            rng.shuffle(indices)
        else:
            indices = rng.sample(range(len(dataset)), requested_size)

        def _raw_samples():
            for idx in indices:
                yield dataset[int(idx)]

        yield from _iter_processed_examples(
            processor=processor,
            samples=_raw_samples(),
            expected=requested_size,
            max_length=max_length,
        )

    return _make_iter(train_dataset, train_size), _make_iter(val_dataset, val_size)


def _load_split(dataset_name: str, split: str) -> Dataset:
    try:
        return load_dataset(dataset_name, split=split)  # type: ignore[arg-type]
    except ValueError:
        logger.warning(
            "Split '%s' not found for %s. Falling back to 'val'.", split, dataset_name
        )
        return load_dataset(dataset_name, split="val")  # type: ignore[arg-type]


def _sample_examples(
    dataset: Dataset, target_size: int, rng: random.Random
) -> Sequence[dict]:
    if target_size >= len(dataset):
        indices = list(range(len(dataset)))
    else:
        indices = rng.sample(range(len(dataset)), target_size)
    return [dataset[int(idx)] for idx in indices]


def _process_examples(
    processor: ProcessorMixin,
    samples: Iterable[dict],
    expected: int,
    max_length: int | None,
) -> list[tuple[dict[str, torch.Tensor], None]]:
    return list(
        _iter_processed_examples(
            processor=processor,
            samples=samples,
            expected=expected,
            max_length=max_length,
        )
    )


def _process_single_example(
    processor: ProcessorMixin,
    sample: dict,
    max_length: int | None,
) -> dict[str, torch.Tensor] | None:
    try:
        prompt = _build_prompt(processor, sample.get("caption", ""))
        call_kwargs = {
            "text": prompt,
            "images": sample.get("image"),
            "padding": True,
            "return_tensors": "pt",
        }
        if max_length is not None:
            call_kwargs.update(
                {
                    "truncation": True,
                    "max_length": max_length,
                }
            )
        inputs = processor(**call_kwargs)
    except Exception as exc:  # pragma: no cover - defensive logging for bad samples
        logger.warning("Skipping sample due to processor failure: %s", exc)
        return None

    cleaned = {
        key: value.detach().clone()
        for key, value in inputs.items()
        if isinstance(value, torch.Tensor)
    }
    if not cleaned:
        return None
    return cleaned


def _iter_processed_examples(
    processor: ProcessorMixin,
    samples: Iterable[dict],
    expected: int,
    max_length: int | None,
) -> Iterable[tuple[dict[str, torch.Tensor], None]]:
    processed_count = 0
    for sample in samples:
        cleaned = _process_single_example(processor, sample, max_length)
        if cleaned is None:
            continue
        yield (cleaned, None)
        processed_count += 1
        if processed_count == expected:
            break

    if processed_count < expected:
        logger.warning(
            "Requested %d samples but only obtained %d after filtering.",
            expected,
            processed_count,
        )


def _build_prompt(processor: ProcessorMixin, caption: str) -> str:
    caption = caption or ""
    if hasattr(processor, "apply_chat_template") and getattr(
        processor, "chat_template", None
    ):
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": caption.strip()},
                ],
            }
        ]
        return processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    return caption.strip()


class _CocoCnDataset:
    """Helper to prepare AIMClab-RUC/COCO-CN samples backed by MS-COCO images."""

    _REPO_ID = "AIMClab-RUC/COCO-CN"
    _ARCHIVE = "coco-cn-version1805v1.1.tar.gz"
    _ROOT = "coco-cn-version1805v1.1"
    _CAPTION_FILES = (
        f"{_ROOT}/imageid.human-written-caption.txt",
        f"{_ROOT}/imageid.manually-translated-caption.txt",
    )
    _SPLIT_FILES = {
        "train": f"{_ROOT}/coco-cn_train.txt",
        "val": f"{_ROOT}/coco-cn_val.txt",
        "test": f"{_ROOT}/coco-cn_test.txt",
    }
    _IMAGE_BASE = "https://images.cocodataset.org"

    def __init__(self, processor: ProcessorMixin, max_length: int | None):
        self._processor = processor
        self._max_length = max_length
        self._split_ids: dict[str, list[str]] = {}
        self._captions: dict[str, list[str]] = {}
        self._load_metadata()

    def prepare_split(
        self,
        *,
        split: str,
        requested_size: int,
        seed: int,
    ) -> list[tuple[dict[str, torch.Tensor], None]]:
        """Load and process a COCO-CN split."""
        return list(
            self.iter_split(split=split, requested_size=requested_size, seed=seed)
        )

    def iter_split(
        self,
        *,
        split: str,
        requested_size: int,
        seed: int,
    ) -> Iterable[tuple[dict[str, torch.Tensor], None]]:
        normalized = self._normalize_split(split)
        available_ids = self._split_ids.get(normalized, [])
        if not available_ids:
            logger.warning(
                "COCO-CN split '%s' is empty. Requested %d samples.",
                split,
                requested_size,
            )
            return []

        rng = random.Random(seed)
        if requested_size >= len(available_ids):
            chosen_ids = available_ids.copy()
            rng.shuffle(chosen_ids)
        else:
            chosen_ids = rng.sample(available_ids, requested_size)

        raw_samples = self._build_samples(chosen_ids, expected=requested_size)

        return _iter_processed_examples(
            processor=self._processor,
            samples=raw_samples,
            expected=requested_size,
            max_length=self._max_length,
        )

    def _build_samples(
        self, image_ids: list[str], *, expected: int
    ) -> Iterable[dict]:
        for image_id in image_ids:
            base_id = self._base_image_id(image_id)
            caption = self._pick_caption(image_id)
            if caption is None:
                continue
            image = self._fetch_image(base_id)
            if image is None:
                continue
            yield {
                "image": image,
                "caption": caption,
            }
            if expected and expected > 0:
                expected -= 1
                if expected == 0:
                    break

    def _pick_caption(self, image_id: str) -> str | None:
        captions = self._captions.get(image_id)
        if not captions:
            return None
        return captions[0]

    def _load_metadata(self):
        archive_path = hf_hub_download(
            repo_id=self._REPO_ID,
            filename=self._ARCHIVE,
            repo_type="dataset",
        )
        with tarfile.open(archive_path, "r:gz") as tar:
            self._captions = self._load_captions(tar)
            self._split_ids = self._load_split_ids(tar)

    def _load_captions(self, tar: tarfile.TarFile) -> dict[str, list[str]]:
        captions: dict[str, list[str]] = {}
        for file_name in self._CAPTION_FILES:
            try:
                member = tar.getmember(file_name)
            except KeyError:
                continue
            data = tar.extractfile(member)
            if data is None:
                continue
            for raw in data:
                line = raw.decode("utf-8").strip()
                if not line or "\t" not in line:
                    continue
                key, text = line.split("\t", 1)
                base_id = key.split("#", 1)[0]
                text = text.strip()
                if not text:
                    continue
                captions.setdefault(base_id, []).append(text)
        return captions

    def _load_split_ids(self, tar: tarfile.TarFile) -> dict[str, list[str]]:
        splits: dict[str, list[str]] = {name: [] for name in self._SPLIT_FILES}
        for split_name, file_name in self._SPLIT_FILES.items():
            try:
                member = tar.getmember(file_name)
            except KeyError:
                continue
            data = tar.extractfile(member)
            if data is None:
                continue
            ids = [line.decode("utf-8").strip() for line in data]
            ids = [line for line in ids if line]
            splits[split_name] = ids
        return splits

    def _normalize_split(self, split: str) -> str:
        lowered = (split or "").lower()
        if lowered in {"validation", "val"}:
            return "val"
        if lowered in {"test", "testing"}:
            return "test"
        return "train"

    @staticmethod
    def _base_image_id(image_id: str) -> str:
        return image_id.split("#", 1)[0] if "#" in image_id else image_id

    def _fetch_image(self, base_id: str) -> Image.Image | None:
        filename = f"{base_id}.jpg"
        parts = base_id.split("_")
        if len(parts) < 3:
            return None
        split_folder = parts[1].lower()
        url = f"{self._IMAGE_BASE}/{split_folder}/{filename}"
        try:
            with urlopen(url) as response:
                payload = response.read()
        except URLError as exc:  # pragma: no cover - network failures
            logger.warning("COCO-CN: failed to fetch %s: %s", url, exc)
            return None
        try:
            with Image.open(BytesIO(payload)) as img:
                return img.convert("RGB")
        except Exception as exc:  # pragma: no cover - corrupted payload handling
            logger.warning("COCO-CN: failed to decode %s: %s", url, exc)
            return None
