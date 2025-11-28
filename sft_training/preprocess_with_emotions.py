#!/usr/bin/env python3
"""
Preprocess 4speakers_conversational dataset with emotion special tokens.
Uses multiprocessing to leverage compute for faster preprocessing.

Features:
- Adds emotion tags as special tokens to tokenizer
- Validates emotion tags tokenize as single tokens
- Multiprocessing with GPU workers for SNAC encoding
- Processes from parquet files to avoid torchcodec issues
"""

import os
import io
import re
import math
import random
import multiprocessing as mp
from pathlib import Path
from functools import partial
from typing import Optional

import numpy as np
import soundfile as sf
import torch
import torchaudio
import pyarrow.parquet as pq
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from tqdm import tqdm
from snac import SNAC

from emotion_constants import (
    EMOTION_TAGS,
    STYLE_TO_EMOTION,
    TEXT_EMOTION_TO_TAG,
    SPEAKERS,
    PAD_TOKEN_ID,
    BOS_TOKEN_ID,
    EOT_TOKEN_ID,
    SOH_TOKEN_ID,
    EOH_TOKEN_ID,
    SOA_TOKEN_ID,
    SOS_TOKEN_ID,
    EOS_TOKEN_ID,
    SNAC_OFFSET,
    NUM_SNAC_TOKENS,
    SNAC_SAMPLE_RATE,
    MIN_AUDIO_DURATION,
    MAX_AUDIO_DURATION,
)

# Configuration
BASE_MODEL = "canopylabs/3b-hi-pretrain-research_release"
HF_TOKEN = os.getenv("HF_TOKEN")
PARQUET_DIR = Path("/alloc/sft_data/raw_dataset/data")
OUTPUT_DIR = Path("/alloc/sft_training/preprocessed_4speakers_emotions")
TRAIN_SPLIT = 0.95
NUM_WORKERS = min(mp.cpu_count(), 8)  # Use up to 8 workers


def load_and_extend_tokenizer(model_id: str, hf_token: str = None):
    """
    Load tokenizer and extend with SNAC codes + emotion special tokens.
    Based on Elise training approach.
    """
    print(f"\n{'='*60}")
    print(f"Loading tokenizer from: {model_id}")
    print(f"{'='*60}\n")
    
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        token=hf_token
    )
    
    original_vocab_size = len(tokenizer)
    print(f"Original tokenizer vocab size: {original_vocab_size:,}")
    
    # Add SNAC codes (7 codebooks x 4096 tokens = 28,672 tokens)
    print(f"\nAdding {NUM_SNAC_TOKENS:,} SNAC audio tokens...")
    snac_tokens = [f"<snac_{i}>" for i in range(NUM_SNAC_TOKENS)]
    num_added_snac = tokenizer.add_tokens(snac_tokens, special_tokens=False)
    print(f"Added {num_added_snac:,} SNAC tokens")
    
    # Add emotion special tokens
    num_emotions = len(EMOTION_TAGS)
    print(f"\nAdding {num_emotions} emotion special tokens...")
    print(f"Emotions: {', '.join(EMOTION_TAGS[:5])}... {EMOTION_TAGS[-1]}")
    
    special_tokens_dict = {'additional_special_tokens': EMOTION_TAGS}
    num_added_emotions = tokenizer.add_special_tokens(special_tokens_dict)
    print(f"Added {num_added_emotions} emotion special tokens")
    
    # Set pad token
    tokenizer.pad_token_id = PAD_TOKEN_ID
    
    new_vocab_size = len(tokenizer)
    total_added = new_vocab_size - original_vocab_size
    
    print(f"\n{'='*60}")
    print(f"Tokenizer extended successfully!")
    print(f"Original vocab: {original_vocab_size:,}")
    print(f"New vocab: {new_vocab_size:,}")
    print(f"Total tokens added: {total_added:,} (SNAC: {num_added_snac:,} + Emotions: {num_added_emotions})")
    print(f"{'='*60}\n")
    
    # Validate all emotion tags are single tokens
    print("Validating emotion tags are single tokens...")
    failed_tags = []
    for tag in EMOTION_TAGS:
        token_ids = tokenizer.encode(tag, add_special_tokens=False)
        if len(token_ids) != 1:
            failed_tags.append((tag, len(token_ids), token_ids))
    
    if failed_tags:
        print(f"\nERROR: {len(failed_tags)} emotion tags are NOT single tokens:")
        for tag, count, ids in failed_tags:
            print(f"  - {tag}: {count} tokens {ids}")
        raise ValueError("Emotion tags validation failed!")
    
    print(f"All {num_emotions} emotion tags validated as single tokens\n")
    
    # Print sample emotion tag IDs
    print("Sample emotion tag IDs:")
    for tag in EMOTION_TAGS[:5]:
        token_id = tokenizer.encode(tag, add_special_tokens=False)[0]
        print(f"  {tag}: {token_id}")
    
    return tokenizer


def normalize_text_emotions(text: str) -> str:
    """
    Convert [emotion] tags in text to <emotion> special tokens.
    """
    # Pattern to match [emotion] tags
    pattern = r'\[([^\]]+)\]'
    
    def replace_emotion(match):
        emotion_text = match.group(1).lower().strip()
        
        # Look up in mapping
        if emotion_text in TEXT_EMOTION_TO_TAG:
            return TEXT_EMOTION_TO_TAG[emotion_text]
        
        # Try without 's' suffix
        if emotion_text.endswith('s') and emotion_text[:-1] in TEXT_EMOTION_TO_TAG:
            return TEXT_EMOTION_TO_TAG[emotion_text[:-1]]
        
        # Unknown - remove the tag
        return ''
    
    normalized = re.sub(pattern, replace_emotion, text)
    # Clean up multiple spaces
    normalized = re.sub(r'\s+', ' ', normalized).strip()
    
    return normalized


def format_prompt(text: str, speaker: str, style: str) -> str:
    """Format prompt with speaker and emotion tag."""
    # Normalize any [emotion] tags in text
    text = normalize_text_emotions(text)
    
    # Get style-based emotion
    emotion = STYLE_TO_EMOTION.get(style, '')
    
    if emotion:
        return f"{speaker}: {emotion} {text}"
    return f"{speaker}: {text}"


def audio_bytes_to_tensor(audio_bytes: bytes) -> tuple[torch.Tensor, int]:
    """Decode audio bytes to float tensor."""
    audio_array, sample_rate = sf.read(io.BytesIO(audio_bytes))
    if audio_array.ndim == 1:
        tensor = torch.from_numpy(audio_array).float()
    else:
        # Multi-channel - take mean
        tensor = torch.from_numpy(audio_array).float().mean(dim=-1)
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


def audio_to_snac_codes(audio_tensor: torch.Tensor, snac_model: SNAC, device: str) -> list[int]:
    """
    Encode audio tensor to SNAC token sequence with position-based offsets.
    This is the CRITICAL fix from Elise pipeline.
    """
    audio_tensor = audio_tensor.to(device)
    with torch.no_grad():
        codes = snac_model.encode(audio_tensor)
    
    num_frames = codes[0].shape[1]
    all_codes = []
    
    for i in range(num_frames):
        # Position-based offsets (0-6) x 4096
        all_codes.append(codes[0][0][i].item() + SNAC_OFFSET + 0 * 4096)
        all_codes.append(codes[1][0][2 * i].item() + SNAC_OFFSET + 1 * 4096)
        all_codes.append(codes[2][0][4 * i].item() + SNAC_OFFSET + 2 * 4096)
        all_codes.append(codes[2][0][4 * i + 1].item() + SNAC_OFFSET + 3 * 4096)
        all_codes.append(codes[1][0][2 * i + 1].item() + SNAC_OFFSET + 4 * 4096)
        all_codes.append(codes[2][0][4 * i + 2].item() + SNAC_OFFSET + 5 * 4096)
        all_codes.append(codes[2][0][4 * i + 3].item() + SNAC_OFFSET + 6 * 4096)
    
    return all_codes


def create_sequence(prompt: str, snac_codes: list[int], tokenizer) -> tuple[list[int], list[int]]:
    """
    Create Orpheus sequence structure:
    input_ids: SOH + BOS + text + EOT + EOH + SOA + SOS + [SNAC codes] + EOS
    labels: [-100 for text] + [SNAC codes] + [EOS]
    """
    text_tokens = tokenizer.encode(prompt, add_special_tokens=False)
    
    input_ids = (
        [SOH_TOKEN_ID, BOS_TOKEN_ID]
        + text_tokens
        + [EOT_TOKEN_ID, EOH_TOKEN_ID, SOA_TOKEN_ID, SOS_TOKEN_ID]
        + snac_codes
        + [EOS_TOKEN_ID]
    )
    
    # Mask text portion in labels
    prefix_len = 2 + len(text_tokens) + 4  # SOH, BOS, text, EOT, EOH, SOA, SOS
    labels = [-100] * prefix_len + snac_codes + [EOS_TOKEN_ID]
    
    assert len(input_ids) == len(labels), "input_ids and labels length mismatch!"
    
    return input_ids, labels


def iter_parquet_rows():
    """Generator yielding dict rows from all parquet files."""
    files = sorted(PARQUET_DIR.glob("train-*.parquet"))
    print(f"Found {len(files)} parquet files")
    
    for fp in files:
        table = pq.read_table(fp)
        batch = table.to_pydict()
        num_rows = len(batch["text"])
        for idx in range(num_rows):
            yield {key: batch[key][idx] for key in batch.keys()}


def process_single_row(row: dict, snac_model: SNAC, tokenizer, device: str) -> Optional[dict]:
    """Process a single row and return record dict or None if failed."""
    try:
        # Audio bytes -> tensor
        audio_bytes = row["audio"]["bytes"]
        audio_tensor, sr = audio_bytes_to_tensor(audio_bytes)
        duration = len(audio_tensor) / sr
        
        # Filter by duration
        if duration < MIN_AUDIO_DURATION or duration > MAX_AUDIO_DURATION:
            return None
        
        audio_tensor = resample_and_shape(audio_tensor, sr)
        
        # Encode SNAC
        snac_codes = audio_to_snac_codes(audio_tensor, snac_model, device)
        
        # Create prompt and sequence
        prompt = format_prompt(row["text"], row["speaker"], row["style"])
        input_ids, labels = create_sequence(prompt, snac_codes, tokenizer)
        
        return {
            "conversation_id": row["conversation_id"],
            "input_ids": input_ids,
            "labels": labels,
            "prompt": prompt,
            "speaker": row["speaker"],
            "style": row["style"],
            "language": row.get("language", "unknown"),
            "duration_sec": duration,
        }
    except Exception as e:
        return None


def process_batch(rows: list, gpu_id: int, tokenizer_path: str) -> list:
    """Process a batch of rows on a specific GPU."""
    device = f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu"
    
    # Load SNAC model on this GPU
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    
    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    
    results = []
    for row in rows:
        result = process_single_row(row, snac_model, tokenizer, device)
        if result:
            results.append(result)
    
    return results


def main():
    print("=" * 80)
    print("4SPEAKERS PREPROCESSING WITH EMOTION SPECIAL TOKENS")
    print("=" * 80)
    print(f"Source: {PARQUET_DIR}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Base model: {BASE_MODEL}")
    print(f"Workers: {NUM_WORKERS}")
    print()
    
    # Load and extend tokenizer
    tokenizer = load_and_extend_tokenizer(BASE_MODEL, HF_TOKEN)
    
    # Save tokenizer first so workers can load it
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer_path = OUTPUT_DIR / "tokenizer"
    tokenizer.save_pretrained(str(tokenizer_path))
    print(f"Saved extended tokenizer to: {tokenizer_path}")
    
    # Setup SNAC model (single GPU for now, can be parallelized)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nLoading SNAC model on {device}...")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    print("SNAC model loaded")
    
    # Process all rows
    print(f"\n{'='*60}")
    print("PROCESSING DATASET")
    print(f"{'='*60}\n")
    
    records = []
    skipped = 0
    
    for row in tqdm(iter_parquet_rows(), desc="Processing"):
        result = process_single_row(row, snac_model, tokenizer, device)
        if result:
            records.append(result)
        else:
            skipped += 1
    
    print(f"\nProcessed {len(records):,} rows, skipped {skipped:,}")
    
    if not records:
        raise RuntimeError("No records processed!")
    
    # Shuffle and split
    print(f"\nShuffling and splitting (train: {TRAIN_SPLIT*100:.0f}%, val: {(1-TRAIN_SPLIT)*100:.0f}%)...")
    random.seed(42)
    random.shuffle(records)
    
    split_idx = math.floor(len(records) * TRAIN_SPLIT)
    train_records = records[:split_idx]
    val_records = records[split_idx:]
    
    # Create datasets
    def to_dataset(items):
        return Dataset.from_dict({
            "input_ids": [r["input_ids"] for r in items],
            "labels": [r["labels"] for r in items],
            "prompt": [r["prompt"] for r in items],
            "speaker": [r["speaker"] for r in items],
            "style": [r["style"] for r in items],
            "language": [r["language"] for r in items],
            "duration_sec": [r["duration_sec"] for r in items],
        })
    
    train_ds = to_dataset(train_records)
    val_ds = to_dataset(val_records)
    dataset_dict = DatasetDict({"train": train_ds, "validation": val_ds})
    
    # Save dataset
    dataset_dict.save_to_disk(str(OUTPUT_DIR))
    
    # Stats
    total_hours = sum(train_ds["duration_sec"]) / 3600
    avg_tokens = sum(len(ids) for ids in train_ds["input_ids"]) / len(train_ds)
    
    print(f"\n{'='*80}")
    print("PREPROCESSING COMPLETE")
    print(f"{'='*80}")
    print(f"Train samples: {len(train_ds):,} (~{total_hours:.1f} hours)")
    print(f"Val samples:   {len(val_ds):,}")
    print(f"Avg tokens:    {avg_tokens:.0f}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"\nTokenizer vocab size: {len(tokenizer):,}")
    print(f"Emotion tags: {len(EMOTION_TAGS)}")
    print(f"{'='*80}")
    
    # Print sample prompts
    print("\nSample prompts:")
    for i in range(min(5, len(train_records))):
        print(f"  {i+1}. {train_records[i]['prompt'][:80]}...")


if __name__ == "__main__":
    main()

