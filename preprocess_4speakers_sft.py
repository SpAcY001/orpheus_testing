#!/usr/bin/env python3
"""
Preprocess 4speakers_conversational dataset for Orpheus TTS finetuning
Adapted from successful Elise pipeline with corrected SNAC tokenization
"""

import os
import sys
import torch
import torchaudio
from datasets import load_from_disk, Dataset, Audio
import datasets
from transformers import AutoTokenizer
from tqdm import tqdm
import multiprocessing as mp
import soundfile as sf
import io

# Add SNAC path
sys.path.append('/alloc/tts_testing/elise_training')

# Import SNAC
try:
    from snac import SNAC
    print("✅ SNAC imported successfully")
except ImportError:
    print("❌ Error: SNAC not found. Installing...")
    os.system("pip install snac")
    from snac import SNAC

# Configuration
INPUT_DATASET = "/alloc/sft_data/dataset"
OUTPUT_DATASET = "/alloc/sft_data/preprocessed_4speakers"
MODEL_NAME = "canopylabs/orpheus-tts-0.1-finetune-prod"
SNAC_OFFSET = 128266  # CRITICAL: Must match Orpheus tokenizer
SAMPLE_RATE = 24000
NUM_WORKERS = min(mp.cpu_count(), 16)  # Use up to 16 cores

# Emotion tags mapping
STYLE_TO_TAG = {
    'humorous': '<laugh>',
    'enthusiastic': '<excited>',
    'casual': '',  # neutral
    'professional': '',  # neutral
    'friendly': ''  # neutral
}

def initialize_models():
    """Initialize SNAC and tokenizer"""
    print("\n" + "="*80)
    print("INITIALIZING MODELS")
    print("="*80)
    
    # Load SNAC
    print("\n📦 Loading SNAC model...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
    snac_model = snac_model.to(device)
    snac_model.device = device  # Store device attribute
    print(f"✅ SNAC loaded on {device}")
    
    # Load tokenizer
    print("\n📦 Loading Orpheus tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
    print(f"✅ Tokenizer loaded (vocab size: {len(tokenizer)})")
    
    return snac_model, tokenizer

def audio_to_snac_tokens(audio_array, sample_rate, snac_model):
    """
    Convert audio to SNAC tokens using CORRECTED tokenization
    This is the KEY FIX from Elise pipeline - position-based offsets!
    """
    device = snac_model.device
    
    # Resample if needed
    if sample_rate != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, SAMPLE_RATE)
        audio_tensor = torch.from_numpy(audio_array).float()
        audio_tensor = resampler(audio_tensor)
    else:
        audio_tensor = torch.from_numpy(audio_array).float()
    
    # Ensure correct shape [1, 1, samples]
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0).unsqueeze(0)
    elif audio_tensor.dim() == 2:
        audio_tensor = audio_tensor.unsqueeze(0)
    
    audio_tensor = audio_tensor.to(device)
    
    # Encode with SNAC
    with torch.no_grad():
        codes = snac_model.encode(audio_tensor)
    
    # CRITICAL FIX: Use position-based offsets (0-6), NOT layer-based!
    # This matches tokenise_speech_dataset.ipynb lines 113-120
    all_codes = []
    num_frames = codes[0].shape[-1]
    
    for i in range(num_frames):
        # Position 0: Layer 0, index i
        all_codes.append(codes[0][0][i].item() + SNAC_OFFSET + 0*4096)
        # Position 1: Layer 1, index 2*i
        all_codes.append(codes[1][0][2*i].item() + SNAC_OFFSET + 1*4096)
        # Position 2: Layer 2, index 4*i
        all_codes.append(codes[2][0][4*i].item() + SNAC_OFFSET + 2*4096)
        # Position 3: Layer 2, index 4*i+1
        all_codes.append(codes[2][0][4*i+1].item() + SNAC_OFFSET + 3*4096)
        # Position 4: Layer 1, index 2*i+1
        all_codes.append(codes[1][0][2*i+1].item() + SNAC_OFFSET + 4*4096)
        # Position 5: Layer 2, index 4*i+2
        all_codes.append(codes[2][0][4*i+2].item() + SNAC_OFFSET + 5*4096)
        # Position 6: Layer 2, index 4*i+3
        all_codes.append(codes[2][0][4*i+3].item() + SNAC_OFFSET + 6*4096)
    
    return all_codes

def format_prompt(text, speaker, style):
    """Format prompt for Orpheus (speaker + optional emotion tag + text)"""
    # Map style to emotion tag
    emotion_tag = STYLE_TO_TAG.get(style, '')
    
    # Format: "SpeakerName: <emotion>Text"
    if emotion_tag:
        prompt = f"{speaker}: {emotion_tag} {text}"
    else:
        prompt = f"{speaker}: {text}"
    
    return prompt

def preprocess_example(example, snac_model, tokenizer):
    """Preprocess a single example"""
    try:
        audio = example['audio']
        
        # Get audio array - handle both decoded and undecoded audio
        if isinstance(audio, dict):
            if 'array' in audio:
                audio_array = audio['array']
                sample_rate = audio['sampling_rate']
            elif 'bytes' in audio:
                # Decode from bytes
                audio_bytes = audio['bytes']
                audio_array, sample_rate = sf.read(io.BytesIO(audio_bytes))
            elif 'path' in audio:
                # Load from path
                audio_array, sample_rate = sf.read(audio['path'])
            else:
                return None
        else:
            return None
        
        # Skip very short or very long audio
        duration = len(audio_array) / sample_rate
        if duration < 0.5 or duration > 30:
            return None
        
        # Convert audio to SNAC tokens
        snac_tokens = audio_to_snac_tokens(audio_array, sample_rate, snac_model)
        
        # Format prompt
        prompt = format_prompt(example['text'], example['speaker'], example['style'])
        
        # Tokenize text
        text_tokens = tokenizer.encode(prompt, add_special_tokens=False)
        
        # Combine: text + SNAC tokens + EOS
        input_ids = text_tokens + snac_tokens + [tokenizer.eos_token_id]
        
        # Verify token IDs are valid
        if any(token_id >= len(tokenizer) or token_id < 0 for token_id in input_ids):
            return None
        
        return {
            'input_ids': input_ids,
            'prompt': prompt,
            'speaker': example['speaker'],
            'style': example['style'],
            'language': example['language'],
            'duration_sec': example['duration_sec'],
            'num_frames': len(snac_tokens) // 7,
            'conversation_id': example['conversation_id'],
            'utterance_id': example['utterance_id']
        }
        
    except Exception as e:
        print(f"Error processing example: {e}")
        return None

def main():
    """Main preprocessing pipeline"""
    print("="*80)
    print("4SPEAKERS SFT DATASET PREPROCESSING")
    print("Adapted from successful Elise pipeline")
    print("="*80)
    
    # Initialize models
    snac_model, tokenizer = initialize_models()
    
    # Load dataset
    print("\n" + "="*80)
    print("LOADING DATASET")
    print("="*80)
    print(f"📁 Loading from: {INPUT_DATASET}")
    
    dataset = load_from_disk(INPUT_DATASET)
    train_data = dataset['train']
    
    print(f"✅ Loaded {len(train_data):,} examples")
    
    # Create train/val split
    print("\n📊 Creating train/val split (95/5)...")
    split_dataset = train_data.train_test_split(test_size=0.05, seed=42)
    train_split = split_dataset['train']
    val_split = split_dataset['test']
    
    print(f"  Train: {len(train_split):,} examples")
    print(f"  Val: {len(val_split):,} examples")
    
    # Preprocess
    print("\n" + "="*80)
    print("PREPROCESSING (SNAC Tokenization)")
    print("="*80)
    print(f"Using corrected position-based SNAC offsets ✅")
    print(f"Processing with {NUM_WORKERS} workers...")
    print()
    
    def process_batch(examples):
        """Process a batch of examples"""
        results = {
            'input_ids': [],
            'prompt': [],
            'speaker': [],
            'style': [],
            'language': [],
            'duration_sec': [],
            'num_frames': [],
            'conversation_id': [],
            'utterance_id': []
        }
        
        for i in range(len(examples['audio'])):
            example = {key: examples[key][i] for key in examples.keys()}
            processed = preprocess_example(example, snac_model, tokenizer)
            
            if processed:
                for key in results.keys():
                    results[key].append(processed[key])
        
        return results
    
    # Set dataset format to not decode audio automatically
    train_split = train_split.cast_column("audio", datasets.Audio(decode=False))
    val_split = val_split.cast_column("audio", datasets.Audio(decode=False))
    
    # Process train split
    print("Processing TRAIN split...")
    train_processed = train_split.map(
        process_batch,
        batched=True,
        batch_size=100,
        remove_columns=train_split.column_names,
        desc="Train"
    )
    
    # Process val split
    print("\nProcessing VAL split...")
    val_processed = val_split.map(
        process_batch,
        batched=True,
        batch_size=100,
        remove_columns=val_split.column_names,
        desc="Val"
    )
    
    print(f"\n✅ Processed {len(train_processed):,} train examples")
    print(f"✅ Processed {len(val_processed):,} val examples")
    
    # Calculate statistics
    avg_tokens_train = sum(len(x) for x in train_processed['input_ids']) / len(train_processed)
    avg_frames_train = sum(train_processed['num_frames']) / len(train_processed)
    total_duration_train = sum(train_processed['duration_sec']) / 3600
    
    print(f"\n📊 TRAIN STATISTICS")
    print(f"  Average tokens per example: {avg_tokens_train:.1f}")
    print(f"  Average SNAC frames: {avg_frames_train:.1f}")
    print(f"  Total duration: {total_duration_train:.2f} hours")
    
    # Save preprocessed dataset
    print("\n" + "="*80)
    print("SAVING PREPROCESSED DATASET")
    print("="*80)
    print(f"📁 Saving to: {OUTPUT_DATASET}")
    
    os.makedirs(OUTPUT_DATASET, exist_ok=True)
    
    # Combine splits
    final_dataset = {
        'train': train_processed,
        'validation': val_processed
    }
    
    from datasets import DatasetDict
    dataset_dict = DatasetDict(final_dataset)
    dataset_dict.save_to_disk(OUTPUT_DATASET)
    
    print(f"✅ Dataset saved!")
    
    # Save tokenizer
    tokenizer_path = os.path.join(OUTPUT_DATASET, "tokenizer")
    tokenizer.save_pretrained(tokenizer_path)
    print(f"✅ Tokenizer saved to: {tokenizer_path}")
    
    # Summary
    print("\n" + "="*80)
    print("✅ PREPROCESSING COMPLETE!")
    print("="*80)
    print(f"\n📊 SUMMARY")
    print(f"  Train examples: {len(train_processed):,}")
    print(f"  Val examples: {len(val_processed):,}")
    print(f"  Total duration: ~{total_duration_train:.1f} hours")
    print(f"  4 speakers: Aarvi, Asha, Bittu, Mira")
    print(f"  5 styles: humorous, enthusiastic, casual, professional, friendly")
    print(f"\n📁 Output: {OUTPUT_DATASET}")
    print(f"\n🎯 Ready for training!")
    print("="*80)

if __name__ == "__main__":
    main()

