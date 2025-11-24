#!/usr/bin/env python3
"""
Search for the dataset on HuggingFace
"""

from huggingface_hub import login, HfApi, list_datasets

# Login
HF_TOKEN = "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"
login(token=HF_TOKEN)

api = HfApi()

print("="*80)
print("SEARCHING FOR DATASETS")
print("="*80)

# Get user info
try:
    user_info = api.whoami(token=HF_TOKEN)
    username = user_info['name']
    print(f"\n✅ Logged in as: {username}")
    print(f"Account type: {user_info.get('type', 'user')}")
    print()
except Exception as e:
    print(f"❌ Error getting user info: {e}")
    username = None

# Search for datasets containing "4speakers" or "conversational"
print("🔍 Searching for datasets with '4speakers' or 'conversational'...")
print()

search_terms = ["4speakers", "conversational", "4speakers_conversational"]

for term in search_terms:
    print(f"Searching for: '{term}'")
    try:
        datasets = list(list_datasets(search=term, token=HF_TOKEN))
        if datasets:
            print(f"Found {len(datasets)} datasets:")
            for i, ds in enumerate(datasets[:10], 1):  # Show first 10
                print(f"  {i}. {ds.id}")
                if hasattr(ds, 'private'):
                    print(f"     Private: {ds.private}")
        else:
            print("  No datasets found")
    except Exception as e:
        print(f"  Error: {e}")
    print()

# List user's own datasets
if username:
    print(f"📁 Your datasets (as {username}):")
    try:
        user_datasets = list(list_datasets(author=username, token=HF_TOKEN))
        if user_datasets:
            for i, ds in enumerate(user_datasets, 1):
                print(f"  {i}. {ds.id}")
                if hasattr(ds, 'private'):
                    print(f"     Private: {ds.private}")
        else:
            print("  No datasets found in your account")
    except Exception as e:
        print(f"  Error: {e}")

print("\n" + "="*80)
print("Please provide the full dataset ID from above (e.g., 'username/dataset-name')")
print("="*80)

