"""
Dataset Validation Script for Elise Fine-tuning
Validates dataset format, checks for corruption, and analyzes emotions
"""

import re
import sys
from collections import Counter
from datasets import load_dataset
from elise_constants import ALL_ELISE_EMOTION_TAGS


def validate_elise_dataset(dataset_id: str = "MrDragonFox/Elise"):
    """
    Validate the Elise dataset:
    1. Check dataset can be loaded
    2. Verify all required columns exist
    3. Check for corrupted/empty samples
    4. Analyze emotion tag distribution
    5. Validate text format
    """
    
    print(f"\n{'='*70}")
    print(f"🔍 VALIDATING DATASET: {dataset_id}")
    print(f"{'='*70}\n")
    
    # ===== STEP 1: Load dataset =====
    print("📥 Loading dataset...")
    try:
        ds = load_dataset(dataset_id, split="train")
        print(f"✅ Dataset loaded successfully: {len(ds):,} samples\n")
    except Exception as e:
        print(f"❌ ERROR: Failed to load dataset: {e}")
        return False
    
    # ===== STEP 2: Check columns =====
    print("🔍 Checking dataset columns...")
    required_cols = ['audio', 'text']
    missing_cols = [col for col in required_cols if col not in ds.column_names]
    
    if missing_cols:
        print(f"❌ ERROR: Missing required columns: {missing_cols}")
        return False
    
    print(f"✅ All required columns present: {ds.column_names}\n")
    
    # ===== STEP 3: Check for corruption =====
    print("🔍 Checking for corrupted or empty samples...")
    
    corrupted_count = 0
    empty_text_count = 0
    empty_audio_count = 0
    
    for i in range(len(ds)):
        try:
            # Access text without decoding audio
            text = ds.data.column('text').to_pylist()[i]
            
            if not text or len(text.strip()) == 0:
                empty_text_count += 1
                if empty_text_count <= 3:
                    print(f"  ⚠️  Sample {i}: Empty text")
            
        except Exception as e:
            corrupted_count += 1
            if corrupted_count <= 3:
                print(f"  ❌ Sample {i}: Corrupted - {e}")
    
    if corrupted_count > 0:
        print(f"\n❌ ERROR: Found {corrupted_count} corrupted samples")
        return False
    
    if empty_text_count > 0:
        print(f"\n⚠️  WARNING: Found {empty_text_count} samples with empty text")
    else:
        print(f"✅ No corrupted samples found\n")
    
    # ===== STEP 4: Analyze emotion tags =====
    print("🔍 Analyzing emotion tag distribution...")
    
    emotion_pattern = r'<([^>]+)>'
    emotion_counter = Counter()
    samples_with_emotions = 0
    samples_without_emotions = 0
    
    text_column = ds.data.column('text').to_pylist()
    
    for text in text_column:
        found_emotions = re.findall(emotion_pattern, text)
        if found_emotions:
            samples_with_emotions += 1
            emotion_counter.update(found_emotions)
        else:
            samples_without_emotions += 1
    
    # Find emotions in dataset
    found_emotion_tags = set(f"<{emotion}>" for emotion in emotion_counter.keys())
    
    print(f"\n📊 Emotion Statistics:")
    print(f"  • Total samples: {len(ds):,}")
    print(f"  • Samples with emotions: {samples_with_emotions:,} ({samples_with_emotions/len(ds)*100:.1f}%)")
    print(f"  • Samples without emotions: {samples_without_emotions:,} ({samples_without_emotions/len(ds)*100:.1f}%)")
    print(f"  • Unique emotion tags found: {len(found_emotion_tags)}")
    print(f"  • Total emotion occurrences: {sum(emotion_counter.values()):,}")
    
    # Check if all Elise emotions are covered
    expected_emotions = set(ALL_ELISE_EMOTION_TAGS)
    missing_emotions = expected_emotions - found_emotion_tags
    extra_emotions = found_emotion_tags - expected_emotions
    
    if missing_emotions:
        print(f"\n⚠️  WARNING: {len(missing_emotions)} emotions from constants not found in dataset:")
        for emotion in sorted(missing_emotions):
            print(f"    - {emotion}")
    
    if extra_emotions:
        print(f"\n⚠️  WARNING: {len(extra_emotions)} unexpected emotions found in dataset:")
        for emotion in sorted(extra_emotions):
            print(f"    - {emotion}")
    
    # Top 10 most common emotions
    print(f"\n📊 Top 10 Most Common Emotions:")
    for i, (emotion, count) in enumerate(emotion_counter.most_common(10), 1):
        pct = count / len(ds) * 100
        print(f"  {i:2d}. <{emotion}> - {count:,} occurrences ({pct:.1f}% of samples)")
    
    # ===== STEP 5: Validate text format =====
    print(f"\n🔍 Analyzing text format...")
    
    text_lengths = [len(text) for text in text_column]
    avg_length = sum(text_lengths) / len(text_lengths)
    min_length = min(text_lengths)
    max_length = max(text_lengths)
    
    print(f"📊 Text Length Statistics:")
    print(f"  • Average: {avg_length:.0f} characters")
    print(f"  • Minimum: {min_length} characters")
    print(f"  • Maximum: {max_length} characters")
    
    # Sample texts
    print(f"\n📝 Sample Texts (first 3):")
    for i, text in enumerate(text_column[:3], 1):
        display_text = text[:150] + "..." if len(text) > 150 else text
        print(f"\n  Sample {i}:")
        print(f"  {display_text}")
        
        # Extract emotions from this sample
        sample_emotions = re.findall(emotion_pattern, text)
        if sample_emotions:
            print(f"  Emotions: {', '.join(f'<{e}>' for e in sample_emotions)}")
        else:
            print(f"  Emotions: None")
    
    # ===== FINAL SUMMARY =====
    print(f"\n{'='*70}")
    print(f"✅ VALIDATION COMPLETE")
    print(f"{'='*70}")
    print(f"Dataset: {dataset_id}")
    print(f"Total samples: {len(ds):,}")
    print(f"Unique emotions: {len(found_emotion_tags)}")
    print(f"Corrupted samples: {corrupted_count}")
    print(f"Empty text samples: {empty_text_count}")
    
    if corrupted_count == 0 and empty_text_count == 0:
        print(f"\n🎉 Dataset is valid and ready for training!")
        return True
    elif corrupted_count > 0:
        print(f"\n❌ Dataset has issues. Please fix corrupted samples before training.")
        return False
    else:
        print(f"\n⚠️  Dataset has warnings but can be used for training.")
        return True


if __name__ == "__main__":
    # Allow custom dataset ID from command line
    dataset_id = sys.argv[1] if len(sys.argv) > 1 else "MrDragonFox/Elise"
    
    success = validate_elise_dataset(dataset_id)
    sys.exit(0 if success else 1)

