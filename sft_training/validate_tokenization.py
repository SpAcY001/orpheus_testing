#!/usr/bin/env python3
"""
Validate tokenization of preprocessed 4speakers dataset with emotion special tokens.

This script:
1. Loads preprocessed samples
2. Decodes input_ids back to text - verifies emotion tags are single tokens
3. Extracts SNAC tokens and decodes to audio
4. Saves sample WAV files for manual verification
"""

import os
import sys
import torch
import numpy as np
import soundfile as sf
from pathlib import Path
from datasets import load_from_disk
from transformers import AutoTokenizer
from snac import SNAC

from emotion_constants import (
    EMOTION_TAGS,
    SOH_TOKEN_ID,
    BOS_TOKEN_ID,
    EOT_TOKEN_ID,
    EOH_TOKEN_ID,
    SOA_TOKEN_ID,
    SOS_TOKEN_ID,
    EOS_TOKEN_ID,
    SNAC_OFFSET,
    SNAC_SAMPLE_RATE,
)

# SNAC token range
SNAC_MIN = SNAC_OFFSET
SNAC_MAX = SNAC_OFFSET + (7 * 4096) - 1  # 156937

OUTPUT_DIR = Path("/alloc/sft_training/validation_outputs")


def validate_emotion_tags(tokenizer):
    """Verify all emotion tags tokenize to single tokens."""
    print("\n" + "="*60)
    print("VALIDATING EMOTION TAGS AS SINGLE TOKENS")
    print("="*60 + "\n")
    
    all_valid = True
    for tag in EMOTION_TAGS:
        token_ids = tokenizer.encode(tag, add_special_tokens=False)
        if len(token_ids) == 1:
            print(f"  ✅ {tag}: token_id={token_ids[0]}")
        else:
            print(f"  ❌ {tag}: {len(token_ids)} tokens -> {token_ids}")
            all_valid = False
    
    if all_valid:
        print(f"\n✅ All {len(EMOTION_TAGS)} emotion tags are single tokens!")
    else:
        print(f"\n❌ Some emotion tags are NOT single tokens!")
    
    return all_valid


def decode_text_portion(input_ids, tokenizer):
    """Extract and decode the text portion (before SNAC tokens)."""
    # Find SOS token position - text ends there
    try:
        sos_idx = input_ids.index(SOS_TOKEN_ID)
        text_ids = input_ids[:sos_idx]
    except ValueError:
        # No SOS found, use all non-SNAC tokens
        text_ids = [t for t in input_ids if t < SNAC_MIN]
    
    # Decode
    decoded = tokenizer.decode(text_ids, skip_special_tokens=False)
    return decoded, text_ids


def extract_snac_tokens(input_ids):
    """Extract SNAC tokens from input_ids."""
    snac_tokens = [t for t in input_ids if SNAC_MIN <= t <= SNAC_MAX]
    return snac_tokens


def decode_snac_to_audio(snac_tokens, snac_model, device):
    """Decode SNAC tokens to audio waveform."""
    if len(snac_tokens) < 7:
        return None
    
    # Ensure we have complete frames (7 tokens per frame)
    num_frames = len(snac_tokens) // 7
    snac_tokens = snac_tokens[:num_frames * 7]
    
    if num_frames == 0:
        return None
    
    # Unpack 7-token frames to 3 codebook levels
    # Frame layout: [L1, L2_even, L3_0, L3_1, L2_odd, L3_2, L3_3]
    l1, l2, l3 = [], [], []
    
    for i in range(num_frames):
        frame = snac_tokens[i*7:(i+1)*7]
        # Remove offset and position-based offset
        l1.append((frame[0] - SNAC_OFFSET) % 4096)
        l2.append((frame[1] - SNAC_OFFSET) % 4096)
        l3.append((frame[2] - SNAC_OFFSET) % 4096)
        l3.append((frame[3] - SNAC_OFFSET) % 4096)
        l2.append((frame[4] - SNAC_OFFSET) % 4096)
        l3.append((frame[5] - SNAC_OFFSET) % 4096)
        l3.append((frame[6] - SNAC_OFFSET) % 4096)
    
    # Convert to tensors
    codes = [
        torch.tensor(l1, dtype=torch.long, device=device).unsqueeze(0),
        torch.tensor(l2, dtype=torch.long, device=device).unsqueeze(0),
        torch.tensor(l3, dtype=torch.long, device=device).unsqueeze(0),
    ]
    
    # Decode with SNAC
    with torch.no_grad():
        z_q = snac_model.quantizer.from_codes(codes)
        audio = snac_model.decoder(z_q)
    
    audio_np = audio[0, 0].cpu().numpy()
    
    # Trim warmup (first 2048 samples)
    if len(audio_np) > 2048:
        audio_np = audio_np[2048:]
    
    return audio_np


def validate_samples(dataset, tokenizer, snac_model, device, num_samples=20):
    """Validate a set of samples with different emotions."""
    print("\n" + "="*60)
    print("VALIDATING SAMPLE TOKENIZATION AND DECODING")
    print("="*60 + "\n")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    # Group samples by emotion/style
    samples_by_style = {}
    for i, sample in enumerate(dataset):
        style = sample.get('style', 'unknown')
        if style not in samples_by_style:
            samples_by_style[style] = []
        if len(samples_by_style[style]) < 4:  # Get 4 samples per style
            samples_by_style[style].append((i, sample))
    
    print(f"Found styles: {list(samples_by_style.keys())}")
    print(f"Samples per style: {[(k, len(v)) for k, v in samples_by_style.items()]}")
    
    validated = 0
    results = []
    
    for style, samples in samples_by_style.items():
        print(f"\n--- Style: {style} ---")
        
        for idx, sample in samples[:2]:  # Process 2 per style
            input_ids = sample['input_ids']
            prompt = sample['prompt']
            speaker = sample['speaker']
            duration = sample.get('duration_sec', 0)
            
            print(f"\n  Sample {idx}:")
            print(f"    Prompt: {prompt[:80]}...")
            print(f"    Speaker: {speaker}, Style: {style}")
            print(f"    Original duration: {duration:.2f}s")
            print(f"    Total tokens: {len(input_ids)}")
            
            # Decode text portion
            decoded_text, text_ids = decode_text_portion(input_ids, tokenizer)
            print(f"    Text tokens: {len(text_ids)}")
            print(f"    Decoded text: {decoded_text}")
            
            # Check for emotion tags in decoded text
            emotion_found = None
            for tag in EMOTION_TAGS:
                if tag in decoded_text:
                    emotion_found = tag
                    # Verify it's a single token
                    tag_id = tokenizer.encode(tag, add_special_tokens=False)
                    if len(tag_id) == 1 and tag_id[0] in text_ids:
                        print(f"    ✅ Emotion tag {tag} found as single token (ID: {tag_id[0]})")
                    else:
                        print(f"    ⚠️ Emotion tag {tag} found but tokenization unclear")
                    break
            
            if not emotion_found and style in ['humorous', 'enthusiastic']:
                print(f"    ⚠️ Expected emotion tag for style '{style}' but none found")
            
            # Extract and decode SNAC tokens
            snac_tokens = extract_snac_tokens(input_ids)
            print(f"    SNAC tokens: {len(snac_tokens)} ({len(snac_tokens)//7} frames)")
            
            if snac_tokens:
                audio = decode_snac_to_audio(snac_tokens, snac_model, device)
                
                if audio is not None and len(audio) > 0:
                    audio_duration = len(audio) / SNAC_SAMPLE_RATE
                    print(f"    ✅ Decoded audio: {audio_duration:.2f}s")
                    
                    # Save audio file
                    filename = f"{validated:02d}_{speaker}_{style}.wav"
                    filepath = OUTPUT_DIR / filename
                    sf.write(filepath, audio, SNAC_SAMPLE_RATE)
                    print(f"    💾 Saved: {filepath}")
                    
                    results.append({
                        'index': idx,
                        'speaker': speaker,
                        'style': style,
                        'prompt': prompt,
                        'emotion_tag': emotion_found,
                        'audio_file': str(filepath),
                        'original_duration': duration,
                        'decoded_duration': audio_duration,
                    })
                    validated += 1
                else:
                    print(f"    ❌ Failed to decode audio")
            else:
                print(f"    ❌ No SNAC tokens found")
    
    return results


def main():
    print("="*80)
    print("TOKENIZATION VALIDATION FOR 4SPEAKERS WITH EMOTION TAGS")
    print("="*80)
    
    # Load tokenizer
    tokenizer_path = "/alloc/sft_training/preprocessed_4speakers_emotions/tokenizer"
    print(f"\nLoading tokenizer from: {tokenizer_path}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)
    print(f"Tokenizer vocab size: {len(tokenizer):,}")
    
    # Validate emotion tags
    if not validate_emotion_tags(tokenizer):
        print("\n❌ Emotion tag validation failed! Aborting.")
        return
    
    # Load dataset
    dataset_path = "/alloc/sft_training/preprocessed_4speakers_emotions"
    print(f"\nLoading dataset from: {dataset_path}")
    ds = load_from_disk(dataset_path)
    train_ds = ds['train']
    print(f"Train samples: {len(train_ds):,}")
    
    # Load SNAC model
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nLoading SNAC model on {device}...")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    print("SNAC model loaded")
    
    # Validate samples
    results = validate_samples(train_ds, tokenizer, snac_model, device)
    
    # Summary
    print("\n" + "="*80)
    print("VALIDATION SUMMARY")
    print("="*80)
    print(f"\nValidated {len(results)} samples")
    print(f"Output directory: {OUTPUT_DIR}")
    print("\nGenerated audio files:")
    for r in results:
        tag_str = f" [{r['emotion_tag']}]" if r['emotion_tag'] else ""
        print(f"  - {Path(r['audio_file']).name}: {r['speaker']}{tag_str} ({r['decoded_duration']:.2f}s)")
    
    print("\n" + "="*80)
    print("Please listen to the audio files to verify quality!")
    print("="*80)


if __name__ == "__main__":
    main()

