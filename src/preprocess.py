#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Preprocess IMDb (50k) for sentiment classification.

Steps:
1) Download & extract IMDb if missing (aclImdb_v1.tar.gz)
2) Lowercase, remove punctuation/special chars
3) Tokenize with nltk.word_tokenize
4) Build vocab (top-K from TRAIN only); reserve PAD=0, OOV=1
5) Convert tokens -> ids
6) Pad/Truncate to fixed lengths (e.g., 25, 50, 100)
7) Save npz per seq length + vocab.json + stats.json

Usage:
    python src/preprocess.py \
        --data_dir data \
        --output_dir data/processed \
        --vocab_size 10000 \
        --seq_lens 25 50 100
"""

import os
import io
import re
import sys
import json
import math
import tarfile
import argparse
import random
import urllib.request
from collections import Counter
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np

try:
    import nltk
    from nltk.tokenize import word_tokenize
except Exception as e:
    print("Installing/initializing NLTK may be required. Run nltk.download('punkt').", file=sys.stderr)
    raise

# Reproducibility seeds
import torch
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

IMDB_URL = "https://ai.stanford.edu/~amaas/data/sentiment/aclImdb_v1.tar.gz"

PAD_TOKEN = "<PAD>"
OOV_TOKEN = "<OOV>"
PAD_ID = 0
OOV_ID = 1

CLEAN_RE = re.compile(r"[^a-z0-9\s]")  # keep lowercase letters, numbers, whitespace


def ensure_nltk():
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        nltk.download("punkt")
    # Newer NLTK sometimes wants this; harmless if missing
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        try:
            nltk.download("punkt_tab")
        except Exception:
            pass


def download_and_extract_imdb(data_dir: str) -> str:
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / "aclImdb_v1.tar.gz"
    extracted_dir = data_dir / "aclImdb"

    if extracted_dir.exists() and (extracted_dir / "train").exists() and (extracted_dir / "test").exists():
        print(f"[ok] IMDb data already present at {extracted_dir}")
        return str(extracted_dir)

    if not archive_path.exists():
        print(f"[dl] Downloading IMDb dataset to {archive_path} ...")
        urllib.request.urlretrieve(IMDB_URL, archive_path)
        print("[dl] Done.")

    print(f"[x] Extracting {archive_path} ...")
    with tarfile.open(archive_path, "r:gz") as tar:
        def is_within_directory(directory, target):
            abs_directory = os.path.abspath(directory)
            abs_target = os.path.abspath(target)
            prefix = os.path.commonprefix([abs_directory, abs_target])
            return prefix == abs_directory

        def safe_extract(tar_obj, path=".", members=None, *, numeric_owner=False):
            for member in tar_obj.getmembers():
                member_path = os.path.join(path, member.name)
                if not is_within_directory(path, member_path):
                    raise Exception("Attempted Path Traversal in Tar File")
            tar_obj.extractall(path, members, numeric_owner=numeric_owner)

        safe_extract(tar, path=data_dir)
    print("[x] Extracted.")
    return str(extracted_dir)


def load_imdb_split(root: str, split: str) -> Tuple[List[str], List[int]]:
    """
    split: 'train' or 'test'
    Labels: pos -> 1, neg -> 0
    """
    texts, labels = [], []
    for label_name, y in [("pos", 1), ("neg", 0)]:
        d = Path(root) / split / label_name
        files = sorted(d.glob("*.txt"))
        for fp in files:
            with io.open(fp, "r", encoding="utf-8", errors="ignore") as f:
                texts.append(f.read())
                labels.append(y)
    assert len(texts) == 25000, f"Expected 25k {split} samples, got {len(texts)}"
    return texts, labels


def clean_text(s: str) -> str:
    s = s.lower()
    s = CLEAN_RE.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize_texts(texts: List[str]) -> List[List[str]]:
    return [word_tokenize(t) for t in texts]


def build_vocab(tokenized_train: List[List[str]], vocab_size: int) -> Dict[str, int]:
    counter = Counter()
    for toks in tokenized_train:
        counter.update(toks)
    # Sort by frequency desc, then token asc for deterministic ties
    most_common = sorted(counter.items(), key=lambda x: (-x[1], x[0]))[: (vocab_size - 2)]
    vocab = {PAD_TOKEN: PAD_ID, OOV_TOKEN: OOV_ID}
    idx = 2
    for tok, _ in most_common:
        vocab[tok] = idx
        idx += 1
    return vocab


def tokens_to_ids(tokens: List[str], vocab: Dict[str, int]) -> List[int]:
    return [vocab.get(tok, OOV_ID) for tok in tokens]


def pad_or_truncate(ids: List[int], max_len: int) -> List[int]:
    if len(ids) >= max_len:
        return ids[:max_len]
    return ids + [PAD_ID] * (max_len - len(ids))


def process_split(
    tokenized_texts: List[List[str]],
    labels: List[int],
    vocab: Dict[str, int],
    seq_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    arr = np.zeros((len(tokenized_texts), seq_len), dtype=np.int32)
    for i, toks in enumerate(tokenized_texts):
        ids = tokens_to_ids(toks, vocab)
        arr[i] = np.array(pad_or_truncate(ids, seq_len), dtype=np.int32)
    y = np.array(labels, dtype=np.int64)
    return arr, y


def save_npz(path: str, X: np.ndarray, y: np.ndarray):
    Path(os.path.dirname(path)).mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, X=X, y=y)


def compute_length_stats(tokenized_texts: List[List[str]]) -> Dict[str, float]:
    lens = [len(t) for t in tokenized_texts]
    if not lens:
        return {}
    return {
        "count": int(len(lens)),
        "min": int(min(lens)),
        "max": int(max(lens)),
        "mean": float(np.mean(lens)),
        "p50": float(np.percentile(lens, 50)),
        "p90": float(np.percentile(lens, 90)),
        "p95": float(np.percentile(lens, 95)),
        "p99": float(np.percentile(lens, 99)),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="data", help="Directory to store raw dataset")
    parser.add_argument("--output_dir", type=str, default="data/processed", help="Where to save processed arrays")
    parser.add_argument("--vocab_size", type=int, default=10000, help="Top-K words to keep (incl. PAD/OOV as 2 slots)")
    parser.add_argument("--seq_lens", type=int, nargs="+", default=[25, 50, 100], help="Sequence lengths to export")
    args = parser.parse_args()

    ensure_nltk()

    imdb_root = download_and_extract_imdb(args.data_dir)

    # Load predefined splits (25k/25k exact)
    print("[*] Loading train/test splits ...")
    train_texts, train_labels = load_imdb_split(imdb_root, "train")
    test_texts, test_labels = load_imdb_split(imdb_root, "test")

    # Clean
    print("[*] Cleaning texts ...")
    train_clean = [clean_text(s) for s in train_texts]
    test_clean = [clean_text(s) for s in test_texts]

    # Tokenize
    print("[*] Tokenizing (NLTK word_tokenize) ... this may take a moment")
    train_tok = tokenize_texts(train_clean)
    test_tok = tokenize_texts(test_clean)

    # Build vocab from TRAIN ONLY
    print(f"[*] Building vocab (top {args.vocab_size}) from TRAIN only ...")
    vocab = build_vocab(train_tok, args.vocab_size)

    # Save vocab
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    vocab_path = Path(args.output_dir) / "vocab.json"
    with open(vocab_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False)
    print(f"[ok] Saved vocab -> {vocab_path} (size={len(vocab)})")

    # Stats
    stats = {
        "train_len_stats": compute_length_stats(train_tok),
        "test_len_stats": compute_length_stats(test_tok),
        "vocab_size": len(vocab),
        "seq_lens": args.seq_lens,
        "notes": "Lowercase + remove punctuation/special chars; NLTK tokenization; PAD=0, OOV=1",
    }
    with open(Path(args.output_dir) / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    # Export arrays for each requested sequence length
    for L in args.seq_lens:
        print(f"[*] Converting to ID sequences & padding/truncating to L={L} ...")
        Xtr, ytr = process_split(train_tok, train_labels, vocab, L)
        Xte, yte = process_split(test_tok, test_labels, vocab, L)

        out_dir_L = Path(args.output_dir) / f"seq_len_{L}"
        out_dir_L.mkdir(parents=True, exist_ok=True)

        save_npz(str(out_dir_L / "train.npz"), Xtr, ytr)
        save_npz(str(out_dir_L / "test.npz"), Xte, yte)

        print(f"[ok] Saved {out_dir_L}/train.npz and test.npz shapes: "
              f"train={Xtr.shape},{ytr.shape} test={Xte.shape},{yte.shape}")

    print("[DONE] Preprocessing complete.")


if __name__ == "__main__":
    main()

