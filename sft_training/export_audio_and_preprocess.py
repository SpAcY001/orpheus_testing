"""
Export audio from HF dataset to WAV files, then preprocess
Workaround for torchcodec requirement
"""

import os
import torch
import torchaudio
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset, Dataset, DatasetDict
from transformers import AutoTokenizer
from snac import SNAC
import soundfile as sf
import numpy as np

# Token IDs (from Elise)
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

# Config
BASE_MODEL = "canopylabs/3b-hi-pretrain-research_release"
HF_TOKEN = os.getenv("HF_TOKEN", "your_token_here")  # Set via environment variable
DATASET_NAME = "bharathkumarK/4speakers_conversational"
OUTPUT_DATASET = "/alloc/sft_training/preprocessed_4speakers"

# Style mapping
STYLE_TO_EMOTION = {
    'humorous': '<laugh>',
    'enthusiastic': '<excited>',
    'casual': '',
    'professional': '',
    'friendly': ''
}

def audio_to_snac_codes(audio_tensor, sample_rate, snac_model):
    """Convert audio to SNAC codes - CORRECTED tokenization"""
    if sample_rate != SNAC_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, SNAC_SAMPLE_RATE)
        audio_tensor = resampler(audio_tensor)
    
    if audio_tensor.ndim == 1:
        audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)
    elif audio_tensor.ndim == 2:
        audio_tensor = audio_tensor.unsqueeze(0)
    
    if audio_tensor.shape[1] > 1:
        audio_tensor = torch.mean(audio_tensor, dim=1, keepdim=True)
    
    device = snac_model.device if hasattr(snac_model, 'device') else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    audio_tensor = audio_tensor.to(device)
    
    with torch.no_grad():
        codes = snac_model.encode(audio_tensor)
    
    # CRITICAL: Position-based offsets
    num_frames = codes[0].shape[1]
    all_codes = []
    
    for i in range(num_frames):
        all_codes.append(codes[0][0][i].item() + SNAC_OFFSET)
        all_codes.append(codes[1][0][2*i].item() + SNAC_OFFSET + 4096)
        all_codes.append(codes[2][0][4*i].item() + SNAC_OFFSET + (2*4096))
        all_codes.append(codes[2][0][(4*i)+1].item() + SNAC_OFFSET + (3*4096))
        all_codes.append(codes[1][0][(2*i)+1].item() + SNAC_OFFSET + (4*4096))
        all_codes.append(codes[2][0][(4*i)+2].item() + SNAC_OFFSET + (5*4096))
        all_codes.append(codes[2][0][(4*i)+3].item() + SNAC_OFFSET + (6*4096))
    
    return all_codes

def create_orpheus_sequence(text, snac_codes, tokenizer):
    """Create Orpheus sequence (Elise format)"""
    text_tokens = tokenizer.encode(text, add_special_tokens=False)
    
    input_ids = (
        [SOH_TOKEN_ID, BOS_TOKEN_ID] +
        text_tokens +
        [EOT_TOKEN_ID, EOH_TOKEN_ID, SOA_TOKEN_ID, SOS_TOKEN_ID] +
        snac_codes +
        [EOS_TOKEN_ID]
    )
    
    text_prefix_len = 2 + len(text_tokens) + 4
    labels = (
        [-100] * text_prefix_len +
        snac_codes +
        [EOS_TOKEN_ID]
    )
    
    return input_ids, labels

def format_prompt(text, speaker, style):
    """Format prompt"""
    emotion = STYLE_TO_EMOTION.get(style, '')
    if emotion:
        return f"{speaker}: {emotion} {text}"
    return f"{speaker}: {text}"

def main():
    print("="*80)
    print("STREAMING DOWNLOAD + PREPROCESSING")
    print("="*80)
    print(f"Model: {BASE_MODEL}")
    print(f"Dataset: {DATASET_NAME}")
    print()
    
    # Initialize
    print("📦 Loading models...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    snac_model.device = device
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, token=HF_TOKEN)
    print(f"✅ SNAC on {device}")
    print(f"✅ Tokenizer (vocab: {len(tokenizer)})")
    
    # Load dataset STREAMING
    print(f"\n📁 Loading dataset (streaming)...")
    dataset = load_dataset(DATASET_NAME, token=HF_TOKEN, split='train', streaming=False)
    print(f"✅ Loaded {len(dataset):,} examples")
    
    # Split
    print(f"\n📊 Creating train/val split...")
    split = dataset.train_test_split(test_size=0.05, seed=42)
    train_data = split['train']
    val_data = split['test']
    print(f"  Train: {len(train_data):,}")
    print(f"  Val: {len(val_data):,}")
    
    # Process function
    def process_split(data, split_name):
        print(f"\n🔄 Processing {split_name}...")
        
        processed = {
            'input_ids': [],
            'labels': [],
            'prompt': [],
            'speaker': [],
            'duration_sec': []
        }
        
        skipped = 0
        
        for idx in tqdm(range(len(data)), desc=split_name):
            try:
                example = data[idx]
                
                # Get audio - should be decoded by load_dataset
                audio = example['audio']
                audio_array = audio['array']
                sample_rate = audio['sampling_rate']
                
                # Convert to tensor
                if isinstance(audio_array, np.ndarray):
                    audio_tensor = torch.from_numpy(audio_array).float()
                else:
                    audio_tensor = audio_array.float()
                
                # Skip invalid
                duration = len(audio_tensor) / sample_rate
                if duration < 0.5 or duration > 30:
                    skipped += 1
                    continue
                
                # SNAC encode
                snac_codes = audio_to_snac_codes(audio_tensor, sample_rate, snac_model)
                
                # Format prompt
                prompt = format_prompt(example['text'], example['speaker'], example['style'])
                
                # Create sequence
                input_ids, labels = create_orpheus_sequence(prompt, snac_codes, tokenizer)
                
                # Verify
                if any(tid >= len(tokenizer) or tid < 0 for tid in input_ids if tid != -100):
                    skipped += 1
                    continue
                
                # Store
                processed['input_ids'].append(input_ids)
                processed['labels'].append(labels)
                processed['prompt'].append(prompt)
                processed['speaker'].append(example['speaker'])
                processed['duration_sec'].append(duration)
                
            except Exception as e:
                print(f"Error at {idx}: {e}")
                skipped += 1
                continue
        
        print(f"✅ Processed {len(processed['input_ids']):,} (skipped {skipped})")
        return processed
    
    # Process both splits
    train_processed = process_split(train_data, "TRAIN")
    val_processed = process_split(val_data, "VAL")
    
    # Create datasets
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
    print(f"Train: {len(train_ds):,} ({total_dur:.1f} hrs)")
    print(f"Val: {len(val_ds):,}")
    print(f"Avg tokens: {avg_tokens:.0f}")
    print(f"Output: {OUTPUT_DATASET}")
    print("="*80)

if __name__ == "__main__":
    main()

