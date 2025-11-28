#!/usr/bin/env python3
"""
Analyze 4speakers_conversational dataset to discover all emotion/style tags.
Generates emotion_constants.py with discovered tags mapped to special tokens.
"""

import os
import re
from collections import Counter
from pathlib import Path
from datasets import load_from_disk
import pyarrow.parquet as pq


def analyze_from_arrow_dataset():
    """Analyze dataset loaded as Arrow format."""
    dataset_path = "/alloc/sft_data/dataset"
    
    print(f"\n{'='*60}")
    print("ANALYZING 4SPEAKERS DATASET FOR EMOTION/STYLE TAGS")
    print(f"{'='*60}\n")
    
    print(f"Loading dataset from: {dataset_path}")
    ds = load_from_disk(dataset_path)
    
    if "train" in ds:
        train_ds = ds["train"]
    else:
        train_ds = ds
    
    # Remove audio column to avoid torchcodec issues
    if 'audio' in train_ds.column_names:
        train_ds = train_ds.remove_columns(['audio'])
        print("Removed audio column to avoid decoding issues")
    
    print(f"Total samples: {len(train_ds):,}")
    print(f"Columns: {train_ds.column_names}")
    
    # Analyze styles
    print(f"\n{'='*60}")
    print("STYLE ANALYSIS")
    print(f"{'='*60}\n")
    
    style_counts = Counter()
    speaker_counts = Counter()
    language_counts = Counter()
    
    # Also look for emotion tags in text (like [laughs], <laugh>, etc.)
    text_emotion_pattern = re.compile(r'\[([^\]]+)\]|<([^>]+)>')
    text_emotions = Counter()
    
    for i, example in enumerate(train_ds):
        style = example.get('style', 'unknown')
        speaker = example.get('speaker', 'unknown')
        language = example.get('language', 'unknown')
        text = example.get('text', '')
        
        style_counts[style] += 1
        speaker_counts[speaker] += 1
        language_counts[language] += 1
        
        # Find emotion tags in text
        matches = text_emotion_pattern.findall(text)
        for match in matches:
            emotion = match[0] or match[1]  # Either [emotion] or <emotion>
            if emotion:
                text_emotions[emotion.lower()] += 1
        
        if (i + 1) % 50000 == 0:
            print(f"  Processed {i+1:,} samples...")
    
    print(f"\nSTYLES ({len(style_counts)} unique):")
    for style, count in style_counts.most_common():
        pct = count / len(train_ds) * 100
        print(f"  {style}: {count:,} ({pct:.1f}%)")
    
    print(f"\nSPEAKERS ({len(speaker_counts)} unique):")
    for speaker, count in speaker_counts.most_common():
        pct = count / len(train_ds) * 100
        print(f"  {speaker}: {count:,} ({pct:.1f}%)")
    
    print(f"\nLANGUAGES ({len(language_counts)} unique):")
    for lang, count in language_counts.most_common():
        pct = count / len(train_ds) * 100
        print(f"  {lang}: {count:,} ({pct:.1f}%)")
    
    if text_emotions:
        print(f"\nEMOTION TAGS IN TEXT ({len(text_emotions)} unique):")
        for emotion, count in text_emotions.most_common(20):
            print(f"  {emotion}: {count:,}")
    
    return {
        'styles': list(style_counts.keys()),
        'speakers': list(speaker_counts.keys()),
        'languages': list(language_counts.keys()),
        'text_emotions': list(text_emotions.keys()),
        'style_counts': dict(style_counts),
        'speaker_counts': dict(speaker_counts),
    }


def generate_emotion_constants(analysis_results: dict):
    """Generate emotion_constants.py based on analysis."""
    
    styles = analysis_results['styles']
    speakers = analysis_results['speakers']
    
    # Map styles to emotion tags
    # Based on the dataset: humorous, enthusiastic, casual, professional, friendly
    style_to_emotion = {
        'humorous': '<laugh>',
        'enthusiastic': '<excited>',
        'casual': '',  # neutral - no tag
        'professional': '',  # neutral - no tag
        'friendly': '',  # neutral - no tag
    }
    
    # Core emotion tags that will be used
    # Include additional common emotions for future flexibility
    emotion_tags = [
        '<laugh>',
        '<excited>',
        '<sigh>',
        '<angry>',
        '<whisper>',
        '<giggle>',
        '<cry>',
        '<gasp>',
        '<chuckle>',
        '<sing>',
    ]
    
    constants_content = f'''"""
4Speakers SFT Dataset Emotion Constants
Generated from dataset analysis - maps styles to emotion special tokens.
"""

# Dataset styles and their emotion tag mappings
# Styles: {', '.join(styles)}
STYLE_TO_EMOTION = {{
    'humorous': '<laugh>',
    'enthusiastic': '<excited>',
    'casual': '',  # neutral - no emotion tag
    'professional': '',  # neutral - no emotion tag
    'friendly': '',  # neutral - no emotion tag
}}

# Speakers in the dataset (4 total)
SPEAKERS = {speakers}

# Emotion special tokens to add to tokenizer
# These will be added as additional_special_tokens so they tokenize as single tokens
EMOTION_TAGS = [
    '<laugh>',
    '<excited>',
    '<sigh>',
    '<angry>',
    '<whisper>',
    '<giggle>',
    '<cry>',
    '<gasp>',
    '<chuckle>',
    '<sing>',
]

# Orpheus special token IDs (from base model)
PAD_TOKEN_ID = 128263  # Padding token
BOS_TOKEN_ID = 128000  # Begin of sequence
EOT_TOKEN_ID = 128009  # End of text turn
SOH_TOKEN_ID = 128259  # Start of Human
EOH_TOKEN_ID = 128260  # End of Human
SOA_TOKEN_ID = 128261  # Start of AI
SOS_TOKEN_ID = 128257  # Start of Speech
EOS_TOKEN_ID = 128258  # End of Speech (audio stop)
SNAC_OFFSET = 128266   # Start of SNAC codes

# SNAC configuration (7 codebooks, 4096 tokens each)
NUM_SNAC_CODEBOOKS = 7
SNAC_CODEBOOK_SIZE = 4096
NUM_SNAC_TOKENS = NUM_SNAC_CODEBOOKS * SNAC_CODEBOOK_SIZE  # 28,672 tokens

# Emotion tag count
NUM_EMOTION_TAGS = len(EMOTION_TAGS)

# Label masking
LABEL_PAD_TOKEN_ID = -100  # Masked positions in labels

# Audio config
SNAC_SAMPLE_RATE = 24000
MIN_AUDIO_DURATION = 0.5  # seconds
MAX_AUDIO_DURATION = 30.0  # seconds
'''
    
    output_path = Path("/alloc/sft_training/emotion_constants.py")
    output_path.write_text(constants_content)
    print(f"\n✅ Generated: {output_path}")
    
    return output_path


def main():
    # Analyze dataset
    results = analyze_from_arrow_dataset()
    
    # Generate constants file
    generate_emotion_constants(results)
    
    print(f"\n{'='*60}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*60}")
    print(f"\nDiscovered:")
    print(f"  - {len(results['styles'])} styles: {results['styles']}")
    print(f"  - {len(results['speakers'])} speakers: {results['speakers']}")
    print(f"  - {len(results['languages'])} languages: {results['languages']}")
    print(f"\nEmotion constants saved to: /alloc/sft_training/emotion_constants.py")


if __name__ == "__main__":
    main()

