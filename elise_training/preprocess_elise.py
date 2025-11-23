"""
Elise Dataset Preprocessing for Orpheus TTS
Converts raw audio+text → SNAC codes with proper sequence structure

Based on Veena3 preprocessing pipeline (report.txt)
"""

import os
import re
import torch
import torchaudio
from pathlib import Path
from tqdm import tqdm
from datasets import load_dataset, Dataset
from transformers import AutoTokenizer
from snac import SNAC

# Orpheus Token IDs (from report.txt)
PAD_TOKEN_ID = 128263  # <custom_token_7>
BOS_TOKEN_ID = 128000  # <|begin_of_text|>
EOT_TOKEN_ID = 128009  # <|eot_id|>
SOH_TOKEN_ID = 128259  # <custom_token_3> Start of Human
EOH_TOKEN_ID = 128260  # <custom_token_4> End of Human  
SOA_TOKEN_ID = 128261  # <custom_token_5> Start of AI
SOS_TOKEN_ID = 128257  # <custom_token_1> Start of Speech
EOS_TOKEN_ID = 128258  # <custom_token_2> End of Speech
SNAC_OFFSET = 128266   # First SNAC code token

# SNAC configuration
SNAC_SAMPLE_RATE = 24000
SNAC_NUM_LAYERS = 7  # 7 codebooks
SNAC_CODEBOOK_SIZE = 4096
SNAC_TOTAL_TOKENS = SNAC_NUM_LAYERS * SNAC_CODEBOOK_SIZE  # 28,672

# Elise → Orpheus Emotion Mapping
# Map Elise's 46 emotions to Orpheus's 10 standard emotions
EMOTION_MAPPING = {
    # Laughter family → laugh
    '<laughs>': '<laugh>',
    '<Chuckle>': '<laugh>',
    '<Chuckles>': '<laugh>',
    '<chuckles>': '<laugh>',
    '<giggles>': '<giggle>',
    '<nervous laughter>': '<laugh>',
    '<laughs nervously>': '<laugh>',
    
    # Sighs/breathing → sigh
    '<sighs>': '<sigh>',
    '<sigh>': '<sigh>',
    '<sighing>': '<sigh>',
    '<exhales>': '<sigh>',
    '<breathes deeply>': '<sigh>',
    '<yawning>': '<sigh>',
    
    # Whispers → whisper
    '<whispers>': '<whisper>',
    
    # Screams/shouts → scream
    '<gasps>': '<scream>',
    '<scoffs>': '<angry>',
    
    # Singing → sing
    '<singing>': '<sing>',
    
    # Moans → curious (soft/questioning tone)
    '<moans>': '<curious>',
    
    # Emotional states → closest match
    '<sadly>': '<sigh>',
    
    # Sounds that don't map → neutral (remove tag)
    '<coughs>': '',
    '<sniffs>': '',
    '<clears throat>': '',
    '<clicks tongue>': '',
    '<stutters>': '',
    '<burps>': '',
    '<chewing>': '',
    '<smacks lips>': '',
    '<kissing noise>': '',
    '<kissing noises>': '',
    '<smooches>': '',
    '<hugging sound>': '',
    '<tapping sounds>': '',
    '<Finger cracks>': '',
    '<fabric rustling>': '',
    '<mouth sounds>': '',
    '<bruit de bouche>': '',  # French: mouth noise
    '<mouchoir éternue>': '',  # French: handkerchief sneeze
    
    # Non-vocal tags → remove
    '<music>': '',
    '<romantic music playing>': '',
    '<sensual music>': '',
    '<long pause>': '',
    '<trails off>': '',
    '<normal volume>': '',
    
    # Foreign language tags → remove
    '<habla en inglés>': '',  # Spanish
    '<sonora>': '',  # Spanish
    '<천잰소리>': '',  # Korean
}

# Orpheus standard 10 emotions
ORPHEUS_EMOTIONS = [
    '<angry>',
    '<curious>',
    '<excited>',
    '<giggle>',
    '<laugh>',
    '<laugh_harder>',
    '<scream>',
    '<sigh>',
    '<sing>',
    '<whisper>',
]


def normalize_emotion_tags(text: str) -> tuple[str, list[str]]:
    """
    Replace Elise emotion tags with Orpheus standard tags.
    Returns: (normalized_text, list_of_emotions_found)
    """
    emotions_found = []
    pattern = r'<([^>]+)>'
    
    def replace_emotion(match):
        full_tag = match.group(0)
        if full_tag in EMOTION_MAPPING:
            replacement = EMOTION_MAPPING[full_tag]
            if replacement:  # Not empty
                emotions_found.append(replacement)
            return replacement
        # Unknown emotion tag - keep as is or remove
        return ''
    
    normalized = re.sub(pattern, replace_emotion, text)
    # Clean up multiple spaces
    normalized = re.sub(r'\s+', ' ', normalized).strip()
    
    return normalized, emotions_found


def encode_audio_to_snac(audio_array: torch.Tensor, sample_rate: int, snac_model) -> list[int]:
    """
    Encode audio waveform to SNAC codes.
    Returns list of token IDs (SNAC codes + SNAC_OFFSET)
    """
    # Resample if needed
    if sample_rate != SNAC_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, SNAC_SAMPLE_RATE)
        audio_array = resampler(audio_array)
    
    # Ensure correct shape for SNAC: (batch, channels, samples)
    if audio_array.ndim == 1:
        audio_array = audio_array.unsqueeze(0).unsqueeze(0)  # Add batch and channel dims
    elif audio_array.ndim == 2:
        audio_array = audio_array.unsqueeze(0)  # Add batch dim
    
    # Ensure mono (channels=1)
    if audio_array.shape[1] > 1:
        audio_array = torch.mean(audio_array, dim=1, keepdim=True)
    
    # Move to GPU if available
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    audio_array = audio_array.to(device)
    snac_model = snac_model.to(device)
    
    # Encode with SNAC
    with torch.no_grad():
        codes = snac_model.encode(audio_array)
    
    # codes is a list of 3 tensors (hierarchical layers)
    # Layer 0: (batch=1, num_frames)
    # Layer 1: (batch=1, num_frames*2)  - 2x temporal resolution
    # Layer 2: (batch=1, num_frames*4)  - 4x temporal resolution
    
    # CRITICAL: Match reference tokenise_audio() from tokenise_speech_dataset.ipynb
    # Offset is POSITION-based (0-6), not layer-based!
    
    if not isinstance(codes, list) or len(codes) != 3:
        raise ValueError(f"Expected 3 SNAC layers, got {type(codes)}")
    
    num_frames = codes[0].shape[1]  # Layer 0 defines number of frames
    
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


def create_orpheus_sequence(
    text: str,
    snac_codes: list[int],
    tokenizer
) -> tuple[list[int], list[int]]:
    """
    Create Orpheus sequence structure:
    input_ids: SOH + BOS + text + EOT + EOH + SOA + SOS + [SNAC codes] + EOS
    labels: [-100 for text] + [SNAC codes] + [EOS]
    
    Based on report.txt structure
    """
    # Normalize emotion tags
    normalized_text, emotions = normalize_emotion_tags(text)
    
    # Tokenize text (without special tokens)
    text_tokens = tokenizer.encode(normalized_text, add_special_tokens=False)
    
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
        [-100] * text_prefix_len +  # Mask all text portion
        snac_codes +                 # Keep SNAC codes
        [EOS_TOKEN_ID]              # Keep EOS
    )
    
    assert len(input_ids) == len(labels), "input_ids and labels length mismatch!"
    
    return input_ids, labels


def preprocess_elise_dataset(
    output_dir: str = "elise_preprocessed",
    max_samples: int = None,
    test_mode: bool = False
):
    """
    Preprocess entire Elise dataset.
    
    Args:
        output_dir: Where to save preprocessed dataset
        max_samples: Limit processing (for testing)
        test_mode: If True, only process 10 samples for quick validation
    """
    print(f"\n{'='*70}")
    print(f"🎯 ELISE PREPROCESSING FOR ORPHEUS TTS")
    print(f"{'='*70}\n")
    
    # Load models
    print("📥 Loading SNAC model...")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz")
    snac_model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    snac_model = snac_model.to(device)
    print(f"✅ SNAC model loaded on {device}\n")
    
    print("📥 Loading Orpheus tokenizer...")
    # Load base Orpheus tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        "canopylabs/orpheus-tts-0.1-pretrained",
        trust_remote_code=True
    )
    
    # Verify it has the 10 Orpheus emotions
    print(f"📊 Tokenizer vocab size: {len(tokenizer):,}")
    print(f"📊 Checking for Orpheus emotion tags...")
    
    missing_emotions = []
    for emotion in ORPHEUS_EMOTIONS:
        token_ids = tokenizer.encode(emotion, add_special_tokens=False)
        if len(token_ids) != 1:
            missing_emotions.append(emotion)
    
    if missing_emotions:
        print(f"⚠️  Missing emotions: {missing_emotions}")
        print(f"🔧 Adding missing emotion tags...")
        tokenizer.add_special_tokens({'additional_special_tokens': missing_emotions})
        print(f"✅ Added {len(missing_emotions)} emotion tags")
    else:
        print(f"✅ All 10 Orpheus emotions already in tokenizer\n")
    
    # Load Elise dataset with streaming to avoid torchcodec requirement
    print("📥 Loading Elise dataset...")
    import datasets
    
    # Try loading with legacy audio handling
    datasets.config.DEFAULT_AUDIO_EXTENSION = "wav"
    
    # Load without audio feature first
    dataset = load_dataset("MrDragonFox/Elise", split="train")
    
    # Try setting audio backend
    try:
        import torchaudio
        torchaudio.set_audio_backend("soundfile")
    except:
        pass
    
    print(f"✅ Loaded {len(dataset):,} samples\n")
    
    if test_mode:
        print("🧪 TEST MODE: Processing only 10 samples\n")
        dataset = dataset.select(range(10))
    elif max_samples:
        print(f"📊 Limiting to {max_samples:,} samples\n")
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    
    # Process dataset
    print(f"🔄 Processing {len(dataset):,} samples...")
    print(f"{'='*70}\n")
    
    processed_samples = []
    skipped = 0
    
    for idx in tqdm(range(len(dataset)), desc="Processing"):
        try:
            # Access text directly from arrow table (no audio decoding yet)
            text = dataset.data.column('text').to_pylist()[idx]
            
            # Skip empty text
            if not text or len(text.strip()) == 0:
                skipped += 1
                continue
            
            # Manually decode audio from embedded bytes
            audio_info = dataset.data.column('audio').to_pylist()[idx]
            audio_bytes = audio_info['bytes']
            
            # Write to temp file and load with torchaudio
            import tempfile
            import io
            
            # Detect audio format from bytes
            audio_format = '.wav'  # Default
            if audio_bytes[:4] == b'RIFF':
                audio_format = '.wav'
            elif audio_bytes[:2] == b'ID' or audio_bytes[:3] == b'ID3':
                audio_format = '.mp3'
            
            # Write bytes to temp file
            with tempfile.NamedTemporaryFile(suffix=audio_format, delete=False) as f:
                f.write(audio_bytes)
                temp_path = f.name
            
            # Load with torchaudio
            audio_array, sample_rate = torchaudio.load(temp_path)
            os.unlink(temp_path)
            
            # Convert to mono if needed
            if audio_array.shape[0] > 1:
                audio_array = audio_array.mean(dim=0, keepdim=True)
            audio_array = audio_array.squeeze()  # Remove channel dim
            
            # Encode audio to SNAC
            snac_codes = encode_audio_to_snac(audio_array, sample_rate, snac_model)
            
            # Create Orpheus sequence
            input_ids, labels = create_orpheus_sequence(text, snac_codes, tokenizer)
            
            # Store
            processed_samples.append({
                'input_ids': input_ids,
                'labels': labels,
                'original_text': text,  # For reference
                'num_snac_frames': len(snac_codes) // SNAC_NUM_LAYERS,
                'duration_sec': len(audio_array) / sample_rate,
            })
            
        except Exception as e:
            print(f"\n⚠️  Error processing sample {idx}: {e}")
            skipped += 1
            continue
    
    print(f"\n{'='*70}")
    print(f"✅ Processing complete!")
    print(f"📊 Successfully processed: {len(processed_samples):,} samples")
    print(f"⚠️  Skipped: {skipped} samples")
    print(f"{'='*70}\n")
    
    # Create HuggingFace Dataset
    print("💾 Creating HuggingFace dataset...")
    processed_dataset = Dataset.from_dict({
        'input_ids': [s['input_ids'] for s in processed_samples],
        'labels': [s['labels'] for s in processed_samples],
        'original_text': [s['original_text'] for s in processed_samples],
        'num_snac_frames': [s['num_snac_frames'] for s in processed_samples],
        'duration_sec': [s['duration_sec'] for s in processed_samples],
    })
    
    # Save dataset
    os.makedirs(output_dir, exist_ok=True)
    processed_dataset.save_to_disk(output_dir)
    
    # Save tokenizer
    tokenizer_dir = os.path.join(output_dir, "tokenizer")
    tokenizer.save_pretrained(tokenizer_dir)
    
    print(f"✅ Dataset saved to: {output_dir}")
    print(f"✅ Tokenizer saved to: {tokenizer_dir}\n")
    
    # Print statistics
    print(f"{'='*70}")
    print(f"📊 DATASET STATISTICS")
    print(f"{'='*70}")
    print(f"Total samples: {len(processed_dataset):,}")
    if len(processed_samples) > 0:
        print(f"Average sequence length: {sum(len(s['input_ids']) for s in processed_samples) / len(processed_samples):.0f} tokens")
        print(f"Average SNAC frames: {sum(s['num_snac_frames'] for s in processed_samples) / len(processed_samples):.0f}")
        print(f"Average duration: {sum(s['duration_sec'] for s in processed_samples) / len(processed_samples):.1f} seconds")
    print(f"{'='*70}\n")
    
    # Sample preview
    print(f"📝 Sample Preview (first 3):")
    for i in range(min(3, len(processed_samples))):
        sample = processed_samples[i]
        print(f"\nSample {i+1}:")
        print(f"  Original text: {sample['original_text'][:100]}...")
        print(f"  Sequence length: {len(sample['input_ids'])} tokens")
        print(f"  SNAC frames: {sample['num_snac_frames']}")
        print(f"  Duration: {sample['duration_sec']:.2f}s")
        print(f"  First 20 input_ids: {sample['input_ids'][:20]}")
        print(f"  First 20 labels: {sample['labels'][:20]}")
    
    print(f"\n{'='*70}")
    print(f"🎉 PREPROCESSING COMPLETE!")
    print(f"{'='*70}\n")
    
    return output_dir


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="elise_preprocessed", help="Output directory")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit number of samples")
    parser.add_argument("--test", action="store_true", help="Test mode (10 samples only)")
    args = parser.parse_args()
    
    preprocess_elise_dataset(
        output_dir=args.output_dir,
        max_samples=args.max_samples,
        test_mode=args.test
    )

