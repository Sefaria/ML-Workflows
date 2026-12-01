"""Data for the allusion classifier: load the pre-split JSONL dataset from GCS (built by
experiments/allusion_classifier/assemble_dataset.py + resplit_dataset.py in Sefaria/translation-engine; see
dataset_card.md at the dataset root), tokenize as a BEREL cross-encoder pair
([CLS] citing [SEP] source [SEP]) with the matched span wrapped in added <mention>/</mention> tokens (see .model),
and compute sqrt-inverse-frequency class weights from the train split's label counts.
"""
import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

GCS_DATASET = "gs://sefaria-ml-models/allusion-detection/data/classifier"
LOCAL_DATA_DIR = os.environ.get("ALLUSION_CLASSIFIER_DATA_DIR", "/tmp/allusion-classifier-data")
FILES = {"train": "train.jsonl", "val": "val.jsonl", "test": "test.jsonl"}
NUM_LABELS = 6


def dataset_file(repo: str, filename: str) -> str:
    """Local path of one dataset file. `repo` is a Hugging Face dataset id or a gs://bucket/prefix mirror of the same
    files. GCS files are downloaded once into LOCAL_DATA_DIR and reused (same convention as error_detection/roshei_tevot:
    the training pods have no Hugging Face token)."""
    if not repo.startswith("gs://"):
        from huggingface_hub import hf_hub_download
        return hf_hub_download(repo, filename, repo_type="dataset")
    from utils.gcs import download_blob_to_path

    bucket, _, prefix = repo[len("gs://"):].partition("/")
    local = Path(LOCAL_DATA_DIR) / bucket / prefix / filename
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        partial = local.with_name(local.name + ".partial")
        download_blob_to_path(bucket, f"{prefix.rstrip('/')}/{filename}", str(partial))
        partial.rename(local)
    return str(local)


def load_rows(split: str, repo: str = GCS_DATASET, max_rows: Optional[int] = None) -> list[dict]:
    rows = []
    with open(dataset_file(repo, FILES[split]), encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if max_rows and len(rows) >= max_rows:
                break
    return rows


def label_map(repo: str = GCS_DATASET) -> dict[str, int]:
    """verdict string -> label id, in the fixed canonical order from label_map.json."""
    with open(dataset_file(repo, "label_map.json"), encoding="utf-8") as handle:
        return json.load(handle)


def class_weights(rows: list[dict], num_labels: int = NUM_LABELS) -> torch.Tensor:
    """sqrt-inverse-frequency class weights from `rows`' labels, normalized to mean 1. See dataset_card.md for why
    sqrt rather than plain inverse: the train split spans a 4-to-5166 count range, and plain inverse-frequency
    weighting would push weight ratios to ~1300x (unstable gradients on the rarest class); sqrt-inverse softens
    that to a trainable ~36x while still correcting the imbalance in the right direction."""
    counts = np.bincount([row["label"] for row in rows], minlength=num_labels).astype(float)
    counts = np.where(counts > 0, counts, 1.0)  # guards an absent class; none should be missing from train
    weights = 1.0 / np.sqrt(counts)
    weights = weights / weights.mean()
    return torch.tensor(weights, dtype=torch.float32)


class PairDataset(Dataset):
    """Pre-tokenized BEREL cross-encoder pairs: [CLS] citing_text_marked [SEP] source_text_marked [SEP], truncated
    symmetrically to max_length (BEREL's 512-token position limit). Rows are kept for provenance (title/chapter/verse/
    source_ref), used by the evaluation flow to report misclassified examples."""

    def __init__(self, rows: list[dict], tokenizer, max_length: int = 512):
        citing = [row["citing_text_marked"] for row in rows]
        source = [row["source_text_marked"] for row in rows]
        enc = tokenizer(citing, source, truncation="longest_first", max_length=max_length, padding=False)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.token_type_ids = enc.get("token_type_ids")
        self.labels = [row["label"] for row in rows]
        self.rows = rows

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        item = {"input_ids": self.input_ids[index], "attention_mask": self.attention_mask[index], "labels": self.labels[index]}
        if self.token_type_ids is not None:
            item["token_type_ids"] = self.token_type_ids[index]
        return item
