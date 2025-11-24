# 4Speakers SFT Pipeline - Complete Plan

**Date:** November 23, 2025  
**Goal:** Finetune Orpheus TTS on high-quality Hindi conversational data

---

## ✅ Phase 1: Data Acquisition (COMPLETE)

### Dataset Downloaded
- **Name:** `bharathkumarK/4speakers_conversational`
- **Size:** 131,218 samples
- **Duration:** 137.10 hours
- **Location:** `/alloc/sft_data/dataset`

### Dataset Characteristics
```
🎤 SPEAKERS (4, well-balanced)
  Aarvi:  32,504 samples (33.46 hours)
  Asha:   33,102 samples (35.53 hours)
  Bittu:  33,100 samples (35.48 hours)
  Mira:   32,512 samples (32.64 hours)

🎭 STYLES (5, evenly distributed)
  humorous: 26,623 samples
  enthusiastic: 26,427 samples
  casual: 26,280 samples
  professional: 26,067 samples
  friendly: 25,821 samples

🌍 LANGUAGES
  Hindi + Hinglish + English (conversational mix)

📊 AUDIO SPECS
  Average duration: 3.76 seconds/sample
  Total: 137.10 hours
```

---

## 🔄 Phase 2: Preprocessing (IN PROGRESS)

### Script Created
- **File:** `/alloc/preprocess_4speakers_sft.py`
- **Based on:** Successful Elise pipeline (50-epoch training)
- **Key Feature:** Corrected SNAC tokenization (position-based offsets)

### Preprocessing Steps
1. **SNAC Tokenization** (24kHz)
   - Position-based offsets (0-6) × 4096
   - Validated via round-trip test (Elise pipeline)
   - 7 tokens per frame structure

2. **Prompt Formatting**
   - Format: `{Speaker}: <emotion> {Text}`
   - Emotion tags: `<laugh>`, `<excited>`, etc.
   - Maps to Orpheus format

3. **Train/Val Split**
   - Train: 95% (~124,657 samples, ~130 hours)
   - Val: 5% (~6,561 samples, ~7 hours)

### Run Preprocessing
```bash
cd /alloc
python3 preprocess_4speakers_sft.py
```

**Expected Output:**
- Preprocessed dataset: `/alloc/sft_data/preprocessed_4speakers/`
- Train split: ~124K examples
- Val split: ~6.5K examples
- Tokenizer saved

---

## 🚀 Phase 3: Training (NEXT)

### Training Configuration

**Base Model:**
- `canopylabs/orpheus-tts-0.1-pretrained` (Hindi base recommended)
- OR `canopylabs/orpheus-tts-0.1-finetune-prod`

**Training Setup:**
```yaml
# config_4speakers_sft.yaml
model_name_or_path: "canopylabs/orpheus-tts-0.1-pretrained"
dataset_path: "/alloc/sft_data/preprocessed_4speakers"
output_dir: "/alloc/sft_data/checkpoints_4speakers"

# Training params
num_train_epochs: 3  # Start with 3, adjust based on results
per_device_train_batch_size: 2  # Adjust for GPU memory
per_device_eval_batch_size: 4
gradient_accumulation_steps: 8  # Effective batch size: 16 per GPU
learning_rate: 2e-5
warmup_steps: 500
logging_steps: 50
eval_steps: 500
save_steps: 500
save_total_limit: 3

# Multi-GPU (8x H200)
fp16: True  # Or bf16 if supported
gradient_checkpointing: True
dataloader_num_workers: 4
```

**Training Command:**
```bash
cd /alloc/tts_testing/finetune

# Copy preprocessed data config
cp /alloc/sft_data/config_4speakers_sft.yaml ./

# Multi-GPU training
torchrun --nproc_per_node=8 train.py --config config_4speakers_sft.yaml

# OR single GPU (testing)
python3 train.py --config config_4speakers_sft.yaml
```

**Expected Timeline:**
- **3 epochs** × ~124K samples = ~372K steps
- With batch size 16 (effective) = ~23,250 steps
- @ ~2 seconds/step = **12-15 hours** (8× H200)

---

## 📊 Phase 4: Evaluation (AFTER TRAINING)

### Evaluation Criteria

1. **Loss Convergence**
   - Initial loss: ~4.5
   - Target loss: <3.5 (based on Elise)
   - Monitor via W&B

2. **Audio Quality**
   - Generate samples at each eval step
   - Check for:
     - Audible speech ✅
     - Clear pronunciation ✅
     - Emotion expression ✅
     - Speaker similarity ✅

3. **Sample Prompts (4 speakers × 5 styles = 20 samples)**
```python
test_prompts = [
    "Aarvi: <laugh> यह तो बहुत मज़ेदार है!",
    "Asha: <excited> आज का दिन कितना शानदार है!",
    "Bittu: मुझे लगता है कि यह सही निर्णय है।",
    "Mira: क्या आप इसके बारे में और बता सकते हैं?",
    # ... more variations
]
```

---

## 🎯 Success Criteria

### Minimum Viable Model (After 3 epochs)
- ✅ Generates audible, clear speech
- ✅ Maintains speaker characteristics (4 distinct voices)
- ✅ Expresses emotions (5 styles)
- ✅ Handles Hindi + Hinglish naturally
- ✅ Average quality: MOS 3.5+/5

### Stretch Goals (Further fine-tuning)
- ⭐ Conversational naturalness (pauses, rhythm)
- ⭐ Code-switching Hindi-English
- ⭐ Consistent speaker identity
- ⭐ High quality: MOS 4.0+/5

---

## 🔀 Parallel Work: Pretraining POC (Background)

While SFT training runs, you can explore pretraining with your large dataset:

### Available Data (from `/alloc/fireredtts/dataset/`)
- **1.1M+ audio files**
- **1,500+ hours**
- **IndicVoices:** 337K samples (premium quality)
- **FilteredDataset:** 769K files

### Pretraining Approach
1. Start with IndicVoices (337K, high quality)
2. Add Tier 1 datasets (432K files)
3. Scale to full dataset if needed

### Pretraining vs SFT
| Aspect | SFT (Current) | Pretraining (Future) |
|--------|---------------|----------------------|
| Data | 137 hours | 1,500+ hours |
| Time | 12-15 hours | ~1-2 weeks |
| Goal | Quick quality | Foundation model |
| Priority | HIGH | MEDIUM |

---

## 📁 File Structure

```
/alloc/
├── sft_data/
│   ├── dataset/                      # Raw HF dataset
│   ├── preprocessed_4speakers/       # Tokenized (to be created)
│   ├── checkpoints_4speakers/        # Training checkpoints
│   └── config_4speakers_sft.yaml     # Training config
│
├── tts_testing/                      # Your Orpheus repo
│   └── finetune/                     # Training scripts
│
├── fireredtts/                       # Large dataset (for pretraining)
│   └── dataset/                      # 1.1M files, 1,500 hours
│
└── dataset_analysis/                 # Dataset reports
```

---

## 🚦 Current Status

| Phase | Status | ETA |
|-------|--------|-----|
| Data Download | ✅ COMPLETE | - |
| Preprocessing | 🔄 READY TO RUN | ~1-2 hours |
| Training | ⏳ PENDING | ~12-15 hours |
| Evaluation | ⏳ PENDING | ~1-2 hours |

---

## 🎯 Next Immediate Actions

### RIGHT NOW
```bash
# 1. Run preprocessing
cd /alloc
python3 preprocess_4speakers_sft.py

# Expected: ~1-2 hours for 131K samples
```

### AFTER PREPROCESSING
```bash
# 2. Create training config
cd /alloc/tts_testing/finetune
cp config.yaml config_4speakers_sft.yaml
# Edit: dataset_path, output_dir, epochs, etc.

# 3. Start training (8x H200)
torchrun --nproc_per_node=8 train.py --config config_4speakers_sft.yaml

# Monitor via W&B
```

### DURING TRAINING (Optional)
```bash
# Explore pretraining with large dataset
cd /alloc/fireredtts/dataset
# Review IndicVoices, start preprocessing pipeline
```

---

## ✅ Confidence Level: HIGH

**Why we'll succeed:**
1. ✅ **Proven pipeline** (Elise worked perfectly)
2. ✅ **High-quality data** (4 speakers, 137 hours, balanced)
3. ✅ **Correct tokenization** (position-based SNAC offsets)
4. ✅ **Strong base model** (Orpheus pretrained on Hindi)
5. ✅ **Clear validation** (round-trip test passed in Elise)

**Expected outcome:**
- **3 epochs = production-quality conversational Hindi TTS**
- **4 distinct speaker voices**
- **5 emotional styles**
- **Natural Hinglish code-switching**

---

## 📞 References

- **Elise Success:** `/alloc/tts_testing/ELISE_SUCCESS_FINAL.md`
- **Dataset Analysis:** `/alloc/dataset_analysis/FINAL_COMPREHENSIVE_REPORT.md`
- **Orpheus Repo:** https://github.com/canopyai/Orpheus-TTS
- **Your Fork:** https://github.com/SpAcY001/tts_testing

---

**Status:** Ready to preprocess! 🚀  
**Next Step:** Run `/alloc/preprocess_4speakers_sft.py`

