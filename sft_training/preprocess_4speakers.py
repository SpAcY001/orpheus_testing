"""
4Speakers Dataset Preprocessing for Orpheus TTS
Using proven Elise pipeline approach with corrected SNAC tokenization
"""

import os
import torch
import torchaudio
from pathlib import Path
from tqdm import tqdm
from datasets import load_from_disk, Dataset, DatasetDict
from transformers import AutoTokenizer
from snac import SNAC
import soundfile as sf

# Orpheus Token IDs (from Elise)
PAD_TOKEN_ID = 128263
BOS_TOKEN_ID = 128000
EOT_TOKEN_ID = 128009
SOH_TOKEN_ID = 128259  # Start of Human
EOH_TOKEN_ID = 128260  # End of Human
SOA_TOKEN_ID = 128261  # Start of AI
SOS_TOKEN_ID = 128257  # Start of Speech
EOS_TOKEN_ID = 128258  # End of Speech
SNAC_OFFSET = 128266

# SNAC config
SNAC_SAMPLE_RATE = 24000

# Model
BASE_MODEL = "canopylabs/3b-hi-pretrain-research_release"
INPUT_DATASET = "/alloc/sft_data/dataset"
OUTPUT_DATASET = "/alloc/sft_training/preprocessed_4speakers"

# Style to emotion mapping
STYLE_TO_EMOTION = {
    'humorous': '<laugh>',
    'enthusiastic': '<excited>',
    'casual': '',
    'professional': '',
    'friendly': ''
}

def audio_to_snac_codes(audio_tensor, sample_rate, snac_model):
    """
    Convert audio to SNAC codes with CORRECTED position-based offsets
    This is the CRITICAL function - must match Elise exactly!
    """
    # Resample if needed
    if sample_rate != SNAC_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, SNAC_SAMPLE_RATE)
        audio_tensor = resampler(audio_tensor)
    
    # Ensure shape: (batch, channels, samples)
    if audio_tensor.ndim == 1:
        audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)
    elif audio_tensor.ndim == 2:
        audio_tensor = audio_tensor.unsqueeze(0)
    
    # Ensure mono
    if audio_tensor.shape[1] > 1:
        audio_tensor = torch.mean(audio_tensor, dim=1, keepdim=True)
    
    # Move to device
    device = snac_model.device if hasattr(snac_model, 'device') else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    audio_tensor = audio_tensor.to(device)
    
    # Encode with SNAC
    with torch.no_grad():
        codes = snac_model.encode(audio_tensor)
    
    # CRITICAL: Position-based offsets (0-6), NOT layer-based!
    # This matches tokenise_speech_dataset.ipynb and Elise preprocessing
    num_frames = codes[0].shape[1]
    
    all_codes = []
    for i in range(num_frames):
        # Position 0: Layer 0, frame i, offset 0*4096
        all_codes.append(codes[0][0][i].item() + SNAC_OFFSET)
        
        # Position 1: Layer 1, frame 2*i, offset 1*4096
        all_codes.append(codes[1][0][2*i].item() + SNAC_OFFSET + 4096)
        
        # Position 2: Layer 2, frame 4*i, offset 2*4096
        all_codes.append(codes[2][0][4*i].item() + SNAC_OFFSET + (2*4096))
        
        # Position 3: Layer 2, frame 4*i+1, offset 3*4096
        all_codes.append(codes[2][0][(4*i)+1].item() + SNAC_OFFSET + (3*4096))
        
        # Position 4: Layer 1, frame 2*i+1, offset 4*4096
        all_codes.append(codes[1][0][(2*i)+1].item() + SNAC_OFFSET + (4*4096))
        
        # Position 5: Layer 2, frame 4*i+2, offset 5*4096
        all_codes.append(codes[2][0][(4*i)+2].item() + SNAC_OFFSET + (5*4096))
        
        # Position 6: Layer 2, frame 4*i+3, offset 6*4096
        all_codes.append(codes[2][0][(4*i)+3].item() + SNAC_OFFSET + (6*4096))
    
    return all_codes

def create_orpheus_sequence(text, snac_codes, tokenizer):
    """
    Create Orpheus sequence structure (from Elise):
    input_ids: SOH + BOS + text + EOT + EOH + SOA + SOS + [SNAC codes] + EOS
    labels: [-100 for text] + [SNAC codes] + [EOS]
    """
    # Tokenize text (without special tokens)
    text_tokens = tokenizer.encode(text, add_special_tokens=False)
    
    # Build sequence
    input_ids = (
        [SOH_TOKEN_ID, BOS_TOKEN_ID] +
        text_tokens +
        [EOT_TOKEN_ID, EOH_TOKEN_ID, SOA_TOKEN_ID, SOS_TOKEN_ID] +
        snac_codes +
        [EOS_TOKEN_ID]
    )
    
    # Build labels (mask text, keep SNAC + EOS)
    text_prefix_len = 2 + len(text_tokens) + 4  # SOH, BOS, text, EOT, EOH, SOA, SOS
    labels = (
        [-100] * text_prefix_len +
        snac_codes +
        [EOS_TOKEN_ID]
    )
    
    assert len(input_ids) == len(labels), "Length mismatch!"
    
    return input_ids, labels

def format_prompt(text, speaker, style):
    """Format prompt for Orpheus"""
    emotion = STYLE_TO_EMOTION.get(style, '')
    if emotion:
        return f"{speaker}: {emotion} {text}"
    return f"{speaker}: {text}"

def load_audio_from_example(example):
    """Load audio from HF dataset example - handle various formats"""
    audio = example['audio']
    
    try:
        # Try direct array access
        if isinstance(audio, dict) and 'array' in audio:
            audio_array = audio['array']
            sample_rate = audio['sampling_rate']
            
            # Convert to tensor if numpy
            if not isinstance(audio_array, torch.Tensor):
                audio_tensor = torch.from_numpy(audio_array).float()
            else:
                audio_tensor = audio_array.float()
            
            return audio_tensor, sample_rate
        
        # Try path access
        if isinstance(audio, dict) and 'path' in audio:
            audio_array, sample_rate = sf.read(audio['path'])
            audio_tensor = torch.from_numpy(audio_array).float()
            return audio_tensor, sample_rate
        
        # Try bytes access
        if isinstance(audio, dict) and 'bytes' in audio:
            import io
            audio_array, sample_rate = sf.read(io.BytesIO(audio['bytes']))
            audio_tensor = torch.from_numpy(audio_array).float()
            return audio_tensor, sample_rate
            
    except Exception as e:
        print(f"Error loading audio: {e}")
        return None, None
    
    return None, None

def preprocess_dataset(dataset, snac_model, tokenizer, split_name):
    """Preprocess entire dataset"""
    print(f"\n🔄 Processing {split_name} ({len(dataset):,} examples)...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    snac_model = snac_model.to(device)
    snac_model.device = device
    
    processed = {
        'input_ids': [],
        'labels': [],
        'prompt': [],
        'speaker': [],
        'duration_sec': []
    }
    
    skipped = 0
    
    for idx in tqdm(range(len(dataset)), desc=split_name):
        try:
            example = dataset[idx]
            
            # Load audio
            audio_tensor, sample_rate = load_audio_from_example(example)
            if audio_tensor is None:
                skipped += 1
                continue
            
            # Skip invalid durations
            duration = len(audio_tensor) / sample_rate
            if duration < 0.5 or duration > 30:
                skipped += 1
                continue
            
            # Convert to SNAC codes
            snac_codes = audio_to_snac_codes(audio_tensor, sample_rate, snac_model)
            
            # Format prompt
            prompt = format_prompt(example['text'], example['speaker'], example['style'])
            
            # Create Orpheus sequence
            input_ids, labels = create_orpheus_sequence(prompt, snac_codes, tokenizer)
            
            # Verify token IDs are valid
            if any(tid >= len(tokenizer) or tid < 0 for tid in input_ids if tid != -100):
                print(f"Invalid token at {idx}")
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

def main():
    print("="*80)
    print("4SPEAKERS PREPROCESSING (Elise-based)")
    print("="*80)
    print(f"Base model: {BASE_MODEL}")
    print(f"Output: {OUTPUT_DATASET}")
    print()
    
    # Initialize
    print("📦 Loading models...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True, token=os.getenv("HF_TOKEN"))
    print(f"✅ SNAC on {device}")
    print(f"✅ Tokenizer (vocab: {len(tokenizer)})")
    
    # Load dataset
    print(f"\n📁 Loading dataset...")
    dataset = load_from_disk(INPUT_DATASET)
    train_data = dataset['train']
    print(f"✅ Loaded {len(train_data):,} examples")
    
    # Split
    print(f"\n📊 Creating train/val split (95/5)...")
    split = train_data.train_test_split(test_size=0.05, seed=42)
    print(f"  Train: {len(split['train']):,}")
    print(f"  Val: {len(split['test']):,}")
    
    # Preprocess
    train_processed = preprocess_dataset(split['train'], snac_model, tokenizer, "TRAIN")
    val_processed = preprocess_dataset(split['test'], snac_model, tokenizer, "VAL")
    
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
    avg_snac = sum(len([t for t in x if t >= SNAC_OFFSET]) for x in train_processed['input_ids']) / len(train_processed['input_ids'])
    
    print("\n" + "="*80)
    print("✅ PREPROCESSING COMPLETE")
    print("="*80)
    print(f"Train: {len(train_ds):,} examples ({total_dur:.1f} hrs)")
    print(f"Val: {len(val_ds):,} examples")
    print(f"Avg total tokens: {avg_tokens:.0f}")
    print(f"Avg SNAC tokens: {avg_snac:.0f}")
    print(f"Output: {OUTPUT_DATASET}")
    print("="*80)
    
    # Verification
    print("\n🔍 TOKENIZATION VERIFICATION:")
    sample = train_ds[0]
    print(f"Sample input_ids length: {len(sample['input_ids'])}")
    print(f"Sample labels length: {len(sample['labels'])}")
    print(f"Prompt: {sample['prompt'][:80]}...")
    
    # Check SNAC token range
    snac_tokens = [t for t in sample['input_ids'] if t >= SNAC_OFFSET]
    if snac_tokens:
        print(f"SNAC tokens: {len(snac_tokens)}")
        print(f"SNAC range: {min(snac_tokens)} - {max(snac_tokens)}")
        print(f"Valid range? {max(snac_tokens) < SNAC_OFFSET + 7*4096}")
    
    print("\n✅ Ready for training!")

if __name__ == "__main__":
    main()

