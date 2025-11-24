#!/usr/bin/env python3
"""
Preprocess 4speakers_conversational dataset from local Parquet snapshot.
Bypass torchcodec by decoding audio bytes manually via soundfile.

Pipeline mirrors Elise preprocessing (correct SNAC position offsets).
"""

import os
import io
import math
import random
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from tqdm import tqdm

from snac import SNAC

# ------------------------------------------------------------------------------
# Orpheus token IDs (from Elise pipeline)
# ------------------------------------------------------------------------------
PAD_TOKEN_ID = 128263
BOS_TOKEN_ID = 128000
EOT_TOKEN_ID = 128009
SOH_TOKEN_ID = 128259
EOH_TOKEN_ID = 128260
SOA_TOKEN_ID = 128261
SOS_TOKEN_ID = 128257
EOS_TOKEN_ID = 128258
SNAC_OFFSET = 128266

SNAC_SAMPLE_RATE = 24000
MIN_DURATION = 0.5
MAX_DURATION = 30.0

# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------
BASE_MODEL = "canopylabs/3b-hi-pretrain-research_release"
TOKEN = os.getenv("HF_TOKEN", "your_token_here")  # Set via environment variable

PARQUET_DIR = Path("/alloc/sft_data/raw_dataset/data")
OUTPUT_DATASET = Path("/alloc/sft_training/preprocessed_4speakers")

TRAIN_SPLIT = 0.95  # 95% train, 5% val

STYLE_TO_EMOTION = {
    "humorous": "<laugh>",
    "enthusiastic": "<excited>",
    "casual": "",
    "professional": "",
    "friendly": "",
}

# ------------------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------------------


def format_prompt(text: str, speaker: str, style: str) -> str:
    emotion = STYLE_TO_EMOTION.get(style, "")
    if emotion:
        return f"{speaker}: {emotion} {text}"
    return f"{speaker}: {text}"


def audio_bytes_to_tensor(audio_bytes: bytes) -> tuple[torch.Tensor, int]:
    """Decode audio bytes to float tensor."""
    audio_array, sample_rate = sf.read(io.BytesIO(audio_bytes))
    if audio_array.ndim == 1:
        tensor = torch.from_numpy(audio_array).float()
    else:
        tensor = torch.from_numpy(audio_array).float().mean(dim=1)
    return tensor, sample_rate


def resample_and_shape(audio_tensor: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Resample to SNAC sample rate and add batch/channel dims."""
    if sample_rate != SNAC_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, SNAC_SAMPLE_RATE)
        audio_tensor = resampler(audio_tensor)

    if audio_tensor.ndim == 1:
        audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)
    elif audio_tensor.ndim == 2:
        audio_tensor = audio_tensor.unsqueeze(0)

    return audio_tensor


def audio_to_snac_codes(audio_tensor: torch.Tensor, snac_model: SNAC) -> list[int]:
    """Encode audio tensor to SNAC token sequence with position-based offsets."""
    device = snac_model.device
    audio_tensor = audio_tensor.to(device)
    with torch.no_grad():
        codes = snac_model.encode(audio_tensor)

    num_frames = codes[0].shape[1]
    all_codes: list[int] = []
    for i in range(num_frames):
        all_codes.append(codes[0][0][i].item() + SNAC_OFFSET)
        all_codes.append(codes[1][0][2 * i].item() + SNAC_OFFSET + 4096)
        all_codes.append(codes[2][0][4 * i].item() + SNAC_OFFSET + (2 * 4096))
        all_codes.append(codes[2][0][4 * i + 1].item() + SNAC_OFFSET + (3 * 4096))
        all_codes.append(codes[1][0][2 * i + 1].item() + SNAC_OFFSET + (4 * 4096))
        all_codes.append(codes[2][0][4 * i + 2].item() + SNAC_OFFSET + (5 * 4096))
        all_codes.append(codes[2][0][4 * i + 3].item() + SNAC_OFFSET + (6 * 4096))
    return all_codes


def create_sequence(prompt: str, snac_codes: list[int], tokenizer) -> tuple[list[int], list[int]]:
    text_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    input_ids = (
        [SOH_TOKEN_ID, BOS_TOKEN_ID]
        + text_tokens
        + [EOT_TOKEN_ID, EOH_TOKEN_ID, SOA_TOKEN_ID, SOS_TOKEN_ID]
        + snac_codes
        + [EOS_TOKEN_ID]
    )
    prefix_len = 2 + len(text_tokens) + 4
    labels = [-100] * prefix_len + snac_codes + [EOS_TOKEN_ID]
    return input_ids, labels


def iter_parquet_rows():
    """Generator yielding dict rows from all parquet files."""
    files = sorted(PARQUET_DIR.glob("train-*.parquet"))
    for fp in files:
        table = pq.read_table(fp)
        batch = table.to_pydict()
        num_rows = len(batch["text"])
        for idx in range(num_rows):
            yield {key: batch[key][idx] for key in batch.keys()}


# ------------------------------------------------------------------------------
# Main
# ------------------------------------------------------------------------------


def main():
    print("=" * 80)
    print("4SPEAKERS PREPROCESSING (Parquet-based)")
    print("=" * 80)
    print(f"Source Parquet dir: {PARQUET_DIR}")
    print(f"Output dataset: {OUTPUT_DATASET}")
    print(f"Base model: {BASE_MODEL}")
    print()

    # Setup models
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    snac_model.device = device
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, token=TOKEN)
    print(f"Tokenizer vocab: {len(tokenizer)}")

    # Storage
    records = []
    skipped = 0

    for row in tqdm(iter_parquet_rows(), desc="Parquet rows"):
        try:
            # Audio bytes -> tensor
            audio_bytes = row["audio"]["bytes"]
            audio_tensor, sr = audio_bytes_to_tensor(audio_bytes)
            duration = len(audio_tensor) / sr
            if duration < MIN_DURATION or duration > MAX_DURATION:
                skipped += 1
                continue
            audio_tensor = resample_and_shape(audio_tensor, sr)

            # Encode SNAC
            snac_codes = audio_to_snac_codes(audio_tensor, snac_model)

            # Prompt + tokens
            prompt = format_prompt(row["text"], row["speaker"], row["style"])
            input_ids, labels = create_sequence(prompt, snac_codes, tokenizer)

            records.append(
                {
                    "conversation_id": row["conversation_id"],
                    "input_ids": input_ids,
                    "labels": labels,
                    "prompt": prompt,
                    "speaker": row["speaker"],
                    "style": row["style"],
                    "duration_sec": duration,
                }
            )
        except Exception as exc:
            skipped += 1
            print(f"Error processing row: {exc}")
            continue

    print(f"✅ Processed {len(records):,} rows, skipped {skipped:,}")
    if not records:
        raise RuntimeError("No records processed. Check decoding pipeline.")

    # Shuffle & split
    random.seed(42)
    random.shuffle(records)
    split_idx = math.floor(len(records) * TRAIN_SPLIT)
    train_records = records[:split_idx]
    val_records = records[split_idx:]

    def to_dataset(items):
        return Dataset.from_dict(
            {
                "input_ids": [r["input_ids"] for r in items],
                "labels": [r["labels"] for r in items],
                "prompt": [r["prompt"] for r in items],
                "speaker": [r["speaker"] for r in items],
                "style": [r["style"] for r in items],
                "duration_sec": [r["duration_sec"] for r in items],
            }
        )

    train_ds = to_dataset(train_records)
    val_ds = to_dataset(val_records)
    dataset_dict = DatasetDict({"train": train_ds, "validation": val_ds})

    # Save
    OUTPUT_DATASET.mkdir(parents=True, exist_ok=True)
    dataset_dict.save_to_disk(str(OUTPUT_DATASET))
    tokenizer.save_pretrained(str(OUTPUT_DATASET / "tokenizer"))

    total_hours = sum(train_ds["duration_sec"]) / 3600
    avg_tokens = sum(len(ids) for ids in train_ds["input_ids"]) / len(train_ds)

    print("=" * 80)
    print("PREPROCESSING COMPLETE")
    print("=" * 80)
    print(f"Train samples: {len(train_ds):,} (~{total_hours:.1f} hrs)")
    print(f"Val samples:   {len(val_ds):,}")
    print(f"Avg tokens:    {avg_tokens:.0f}")
    print(f"Output: {OUTPUT_DATASET}")
    print("=" * 80)


if __name__ == "__main__":
    main()

