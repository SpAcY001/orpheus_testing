#!/usr/bin/env python3
"""
Download the SFT dataset from HuggingFace for Orpheus fine-tuning
"""

import os
from huggingface_hub import login, snapshot_download
from datasets import load_dataset

# Configuration
HF_TOKEN = os.getenv("HF_TOKEN", "your_token_here")  # Set via environment variable
DATASET_NAME = "4speakers_conversational"
OUTPUT_DIR = "/alloc/sft_data"

def main():
    print("="*80)
    print("DOWNLOADING SFT DATASET FROM HUGGINGFACE")
    print("="*80)
    print(f"\nDataset: {DATASET_NAME}")
    print(f"Output Directory: {OUTPUT_DIR}")
    print()
    
    # Login to HuggingFace
    print("🔐 Logging in to HuggingFace...")
    login(token=HF_TOKEN)
    print("✅ Logged in successfully!")
    print()
    
    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Try to load the dataset
    print(f"📦 Loading dataset: {DATASET_NAME}")
    print("⏳ This may take a few minutes depending on dataset size...")
    print()
    
    try:
        # First, try to load it as a standard dataset
        dataset = load_dataset(DATASET_NAME, token=HF_TOKEN)
        
        print("✅ Dataset loaded successfully!")
        print()
        print("="*80)
        print("DATASET INFORMATION")
        print("="*80)
        print(f"\nDataset: {dataset}")
        print()
        
        # Print splits
        if hasattr(dataset, 'keys'):
            print(f"Splits: {list(dataset.keys())}")
            for split_name in dataset.keys():
                split_data = dataset[split_name]
                print(f"\n{split_name.upper()} split:")
                print(f"  - Number of examples: {len(split_data):,}")
                if len(split_data) > 0:
                    print(f"  - Features: {list(split_data.features.keys())}")
                    print(f"  - First example keys: {list(split_data[0].keys())}")
        
        # Save to disk
        save_path = os.path.join(OUTPUT_DIR, "dataset")
        print(f"\n💾 Saving dataset to: {save_path}")
        dataset.save_to_disk(save_path)
        print("✅ Dataset saved successfully!")
        
        # Print sample
        if 'train' in dataset:
            print("\n" + "="*80)
            print("SAMPLE DATA (First Example)")
            print("="*80)
            sample = dataset['train'][0]
            for key, value in sample.items():
                if isinstance(value, (str, int, float)):
                    print(f"\n{key}: {value}")
                elif isinstance(value, dict):
                    print(f"\n{key}: {value}")
                else:
                    print(f"\n{key}: {type(value)} (length: {len(value) if hasattr(value, '__len__') else 'N/A'})")
        
        print("\n" + "="*80)
        print("DOWNLOAD COMPLETE!")
        print("="*80)
        print(f"\n✅ Dataset saved to: {save_path}")
        print(f"✅ Ready for preprocessing!")
        
        return dataset
        
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        print()
        print("Trying alternative approach - searching for dataset...")
        
        # Try with user namespace
        possible_names = [
            DATASET_NAME,
            f"ritwikreddy99/{DATASET_NAME}",
            f"redgod/{DATASET_NAME}",
            f"SpAcY001/{DATASET_NAME}"
        ]
        
        for name in possible_names:
            try:
                print(f"Trying: {name}")
                dataset = load_dataset(name, token=HF_TOKEN)
                print(f"✅ Success with: {name}")
                
                # Save to disk
                save_path = os.path.join(OUTPUT_DIR, "dataset")
                dataset.save_to_disk(save_path)
                print(f"✅ Dataset saved to: {save_path}")
                
                return dataset
            except Exception as e:
                print(f"  ❌ Failed: {str(e)[:100]}")
                continue
        
        print("\n❌ Could not find dataset. Please verify:")
        print("  1. Dataset name is correct")
        print("  2. You have access to the dataset")
        print("  3. Dataset is public or token has permissions")
        
        return None

if __name__ == "__main__":
    main()

