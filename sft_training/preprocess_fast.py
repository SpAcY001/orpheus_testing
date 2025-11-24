#!/usr/bin/env python3
"""
Fast preprocessing for 4speakers SFT dataset
Optimized for speed with proper batching
"""

import os
import sys
import torch
import torchaudio
from datasets import load_from_disk, DatasetDict
from transformers import AutoTokenizer
from tqdm import tqdm
import numpy as np

sys.path.append('/alloc/tts_testing/elise_training')
from snac import SNAC

# Configuration
INPUT_DATASET = "/alloc/sft_data/dataset"
OUTPUT_DATASET = "/alloc/sft_training/preprocessed_4speakers"
BASE_MODEL = "canopylabs/orpheus-3b-0.1-pretrained"  # Use standard pretrained
SNAC_OFFSET = 128266
SAMPLE_RATE = 24000

def initialize_models():
    """Initialize SNAC and tokenizer"""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    print(f"📦 Loading SNAC (device: {device})...")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    
    print(f"📦 Loading tokenizer from: {BASE_MODEL}...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    
    return snac_model, tokenizer, device

def audio_to_snac_tokens(audio_array, sample_rate, snac_model, device):
    """Convert audio to SNAC tokens - CORRECTED tokenization"""
    # Resample if needed
    if sample_rate != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, SAMPLE_RATE)
        audio_tensor = torch.from_numpy(audio_array).float()
        audio_tensor = resampler(audio_tensor)
    else:
        audio_tensor = torch.from_numpy(audio_array).float()
    
    # Ensure shape [1, 1, samples]
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)
    elif audio_tensor.dim() == 2:
        audio_tensor = audio_tensor.unsqueeze(0)
    
    audio_tensor = audio_tensor.to(device)
    
    # Encode with SNAC
    with torch.no_grad():
        codes = snac_model.encode(audio_tensor)
    
    # CRITICAL: Position-based offsets (0-6), NOT layer-based!
    all_codes = []
    num_frames = codes[0].shape[-1]
    
    for i in range(num_frames):
        all_codes.append(codes[0][0][i].item() + SNAC_OFFSET + 0*4096)  # pos 0
        all_codes.append(codes[1][0][2*i].item() + SNAC_OFFSET + 1*4096)  # pos 1
        all_codes.append(codes[2][0][4*i].item() + SNAC_OFFSET + 2*4096)  # pos 2
        all_codes.append(codes[2][0][4*i+1].item() + SNAC_OFFSET + 3*4096)  # pos 3
        all_codes.append(codes[1][0][2*i+1].item() + SNAC_OFFSET + 4*4096)  # pos 4
        all_codes.append(codes[2][0][4*i+2].item() + SNAC_OFFSET + 5*4096)  # pos 5
        all_codes.append(codes[2][0][4*i+3].item() + SNAC_OFFSET + 6*4096)  # pos 6
    
    return all_codes

def format_prompt(text, speaker, style):
    """Format prompt for Orpheus"""
    # Map styles to emotion tags
    style_map = {
        'humorous': '<laugh>',
        'enthusiastic': '<excited>',
        'casual': '',
        'professional': '',
        'friendly': ''
    }
    emotion = style_map.get(style, '')
    return f"{speaker}: {emotion} {text}".strip()

def preprocess_dataset(dataset, snac_model, tokenizer, device, split_name):
    """Preprocess entire dataset - OPTIMIZED"""
    print(f"\n🔄 Processing {split_name} split ({len(dataset):,} examples)...")
    
    # Set format to get decoded audio
    dataset = dataset.with_format("torch")
    
    processed_data = {
        'input_ids': [],
        'prompt': [],
        'speaker': [],
        'duration_sec': []
    }
    
    skipped = 0
    
    for idx in tqdm(range(len(dataset)), desc=split_name):
        try:
            example = dataset[idx]
            audio = example['audio']
            
            # Get audio data - handle tensor or dict
            if isinstance(audio, dict):
                if 'array' in audio:
                    audio_array = audio['array']
                    if isinstance(audio_array, torch.Tensor):
                        audio_array = audio_array.numpy()
                    sample_rate = audio['sampling_rate']
                else:
                    skipped += 1
                    continue
            elif isinstance(audio, torch.Tensor):
                audio_array = audio.numpy()
                sample_rate = SAMPLE_RATE
            else:
                skipped += 1
                continue
            
            # Skip very short/long audio
            duration = len(audio_array) / sample_rate
            if duration < 0.5 or duration > 30:
                skipped += 1
                continue
            
            # Convert to SNAC tokens
            snac_tokens = audio_to_snac_tokens(audio_array, sample_rate, snac_model, device)
            
            # Format prompt
            prompt = format_prompt(example['text'], example['speaker'], example['style'])
            
            # Tokenize text
            text_tokens = tokenizer.encode(prompt, add_special_tokens=False)
            
            # Combine: text + SNAC + EOS
            input_ids = text_tokens + snac_tokens + [tokenizer.eos_token_id]
            
            # Store
            processed_data['input_ids'].append(input_ids)
            processed_data['prompt'].append(prompt)
            processed_data['speaker'].append(example['speaker'])
            processed_data['duration_sec'].append(duration)
            
        except Exception as e:
            print(f"Error at {idx}: {e}")
            skipped += 1
            continue
    
    print(f"✅ Processed {len(processed_data['input_ids']):,} examples (skipped {skipped})")
    return processed_data

def main():
    print("="*80)
    print("FAST 4SPEAKERS PREPROCESSING")
    print("="*80)
    print(f"Base model: {BASE_MODEL}")
    print(f"Output: {OUTPUT_DATASET}")
    print()
    
    # Initialize
    snac_model, tokenizer, device = initialize_models()
    
    # Load dataset
    print(f"\n📁 Loading dataset...")
    dataset = load_from_disk(INPUT_DATASET)
    train_data = dataset['train']
    
    # Split
    print(f"\n📊 Creating train/val split (95/5)...")
    split = train_data.train_test_split(test_size=0.05, seed=42)
    
    # Preprocess
    train_processed = preprocess_dataset(split['train'], snac_model, tokenizer, device, "TRAIN")
    val_processed = preprocess_dataset(split['test'], snac_model, tokenizer, device, "VAL")
    
    # Create datasets
    from datasets import Dataset
    train_ds = Dataset.from_dict(train_processed)
    val_ds = Dataset.from_dict(val_processed)
    
    # Save
    print(f"\n💾 Saving to {OUTPUT_DATASET}...")
    os.makedirs(OUTPUT_DATASET, exist_ok=True)
    
    dataset_dict = DatasetDict({
        'train': train_ds,
        'validation': val_ds
    })
    dataset_dict.save_to_disk(OUTPUT_DATASET)
    
    # Save tokenizer
    tokenizer_path = os.path.join(OUTPUT_DATASET, "tokenizer")
    tokenizer.save_pretrained(tokenizer_path)
    
    # Stats
    total_dur = sum(train_processed['duration_sec']) / 3600
    avg_tokens = sum(len(x) for x in train_processed['input_ids']) / len(train_processed['input_ids'])
    
    print("\n" + "="*80)
    print("✅ PREPROCESSING COMPLETE")
    print("="*80)
    print(f"Train: {len(train_ds):,} examples (~{total_dur:.1f} hrs)")
    print(f"Val: {len(val_ds):,} examples")
    print(f"Avg tokens: {avg_tokens:.0f}")
    print(f"Output: {OUTPUT_DATASET}")
    print("="*80)

if __name__ == "__main__":
    main()

