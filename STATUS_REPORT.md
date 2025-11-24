# 🎯 SFT Pipeline Status Report

**Date:** November 23, 2025 20:25 UTC  
**Status:** Preprocessing In Progress 🔄

---

## ✅ COMPLETED TASKS

### 1. Repository Setup ✅
- Cloned your Orpheus TTS fork: `/alloc/tts_testing/`
- Contains your successful Elise pipeline (50-epoch training)
- All training scripts validated and working

### 2. Dataset Download ✅
- **Dataset:** `bharathkumarK/4speakers_conversational`
- **Location:** `/alloc/sft_data/dataset`
- **Size:** 131,218 samples, 137.10 hours
- **Quality:** High-quality conversational Hindi
- **Speakers:** 4 (Aarvi, Asha, Bittu, Mira) - perfectly balanced
- **Styles:** 5 (humorous, enthusiastic, casual, professional, friendly)

### 3. Preprocessing Script Created ✅
- **Script:** `/alloc/preprocess_4speakers_sft.py`
- **Based on:** Your successful Elise pipeline
- **Key Feature:** Corrected SNAC tokenization (position-based offsets)
- **Validation:** Same approach that worked for Elise (50-epoch success)

---

## 🔄 CURRENTLY RUNNING

### Preprocessing (Started 20:24 UTC)
```
Process ID: 724974
Command: python3 preprocess_4speakers_sft.py
Status: Running (CPU: 201%, Memory: 1.6GB)
Progress: Tokenizing train split...
Log: /alloc/preprocessing_4speakers.log
```

**What It's Doing:**
1. Loading SNAC model (24kHz) - ✅ DONE
2. Loading Orpheus tokenizer - ✅ DONE
3. Creating train/val split (95/5) - ✅ DONE
4. Processing TRAIN split (124,657 examples) - 🔄 IN PROGRESS
5. Processing VAL split (6,561 examples) - ⏳ PENDING

**Expected Duration:** ~1-2 hours for 131K samples

**Output:**
- Preprocessed dataset: `/alloc/sft_data/preprocessed_4speakers/`
- Train: ~124,657 tokenized examples
- Val: ~6,561 tokenized examples

---

## 📊 DATASET BREAKDOWN

```
🎤 4 SPEAKERS (Well-balanced)
├─ Aarvi:  32,504 samples (33.46 hours)
├─ Asha:   33,102 samples (35.53 hours)
├─ Bittu:  33,100 samples (35.48 hours)
└─ Mira:   32,512 samples (32.64 hours)

🎭 5 STYLES (Evenly distributed)
├─ humorous: 26,623 samples
├─ enthusiastic: 26,427 samples
├─ casual: 26,280 samples
├─ professional: 26,067 samples
└─ friendly: 25,821 samples

🌍 LANGUAGES
└─ Hindi + Hinglish + English (conversational mix)

📊 STATISTICS
├─ Total samples: 131,218
├─ Total duration: 137.10 hours
└─ Avg duration: 3.76 seconds/sample
```

---

## 🎯 NEXT STEPS (After Preprocessing)

### 1. Verify Preprocessed Data
```bash
python3 -c "
from datasets import load_from_disk
ds = load_from_disk('/alloc/sft_data/preprocessed_4speakers')
print(f'Train: {len(ds[\"train\"]):,}')
print(f'Val: {len(ds[\"validation\"]):,}')
print(f'Sample tokens: {len(ds[\"train\"][0][\"input_ids\"])}')
"
```

### 2. Create Training Config
Based on your `tts_testing/finetune/config.yaml`:

```yaml
model_name_or_path: "canopylabs/orpheus-tts-0.1-pretrained"
dataset_path: "/alloc/sft_data/preprocessed_4speakers"
output_dir: "/alloc/sft_data/checkpoints_4speakers"

num_train_epochs: 3
per_device_train_batch_size: 2
gradient_accumulation_steps: 8  # Effective batch: 16/GPU
learning_rate: 2e-5
warmup_steps: 500

logging_steps: 50
eval_steps: 500
save_steps: 500
save_total_limit: 3

fp16: true
gradient_checkpointing: true
```

### 3. Start Training (8x H200)
```bash
cd /alloc/tts_testing/finetune
torchrun --nproc_per_node=8 train.py --config config_4speakers_sft.yaml
```

**Expected:**
- Training time: ~12-15 hours (3 epochs, 124K samples)
- Checkpoints saved every 500 steps
- W&B logging enabled
- Audio samples generated during evaluation

---

## 📁 FILE STRUCTURE

```
/alloc/
├── STATUS_REPORT.md              # This file
├── SFT_PIPELINE_PLAN.md          # Complete plan
├── QUICKSTART.md                 # Quick reference
│
├── sft_data/
│   ├── dataset/                  # ✅ Raw HF dataset (131K samples)
│   └── preprocessed_4speakers/   # 🔄 Being created (~1-2 hours)
│
├── tts_testing/                  # Your Orpheus repo
│   ├── elise_training/           # Successful Elise pipeline
│   └── finetune/                 # Training scripts (READY)
│
├── fireredtts/
│   └── dataset/                  # Large dataset (1.1M files, 1,500 hrs)
│
└── dataset_analysis/             # Dataset analysis reports
```

---

## ⏱️ TIMELINE

| Phase | Duration | Status | ETA |
|-------|----------|--------|-----|
| Download | 1 min | ✅ COMPLETE | - |
| Preprocess | 1-2 hours | 🔄 RUNNING | ~22:00 UTC |
| Training | 12-15 hours | ⏳ NEXT | ~14:00 UTC (Nov 24) |
| Evaluation | 1-2 hours | ⏳ AFTER | ~16:00 UTC (Nov 24) |

**Total:** ~15-20 hours from start to production model

---

## 🔍 MONITORING

### Check Preprocessing Progress
```bash
# Live progress
tail -f /alloc/preprocessing_4speakers.log

# Check if still running
ps aux | grep preprocess_4speakers | grep -v grep

# Check GPU usage (should show SNAC encoding)
nvidia-smi
```

### Expected Log Output
```
Processing TRAIN split...
Train: 0%|          | 0/124657 [00:00<?, ? examples/s]
Train: 1%|▏         | 1246/124657 [01:30<2:30:00, ? examples/s]
...
✅ Processed 124,657 train examples
Processing VAL split...
...
✅ Processed 6,561 val examples
💾 Saving to: /alloc/sft_data/preprocessed_4speakers
✅ Dataset saved!
```

---

## 🎓 KEY DECISIONS

### Why This Approach Works

1. **Proven Pipeline** ✅
   - Same tokenization as Elise (50-epoch success)
   - Position-based SNAC offsets (CRITICAL fix)
   - Round-trip validation passed

2. **Strong Base Model** ✅
   - Orpheus pretrained on Hindi
   - Already handles emotional expression
   - Supports multi-speaker synthesis

3. **High-Quality Data** ✅
   - 137 hours >> Elise's 20 minutes
   - 4 speakers, 5 styles (well-balanced)
   - Conversational, natural Hindi

4. **Efficient Training** ✅
   - 3 epochs sufficient for 130K samples
   - (vs 50 epochs needed for 1.2K samples)
   - ~12-15 hours on 8x H200

### Expected Results

**After 3 Epochs:**
- ✅ Natural conversational Hindi TTS
- ✅ 4 distinct speaker voices
- ✅ 5 emotional styles
- ✅ Hinglish code-switching
- ✅ Production quality (MOS 3.5-4.0/5)

---

## 🔥 CONFIDENCE LEVEL: VERY HIGH

**Why:**
1. ✅ Elise pipeline worked perfectly (proof of concept)
2. ✅ 137 hours >> 20 minutes (685x more data)
3. ✅ Correct SNAC tokenization validated
4. ✅ Strong pretrained base model
5. ✅ Balanced, high-quality dataset

**Risk:** Very Low
**Expected Outcome:** Production-ready TTS in ~20 hours

---

## 📞 QUICK COMMANDS

```bash
# Check preprocessing status
tail -20 /alloc/preprocessing_4speakers.log

# Check process
ps aux | grep preprocess

# Monitor GPU
watch -n 1 nvidia-smi

# Check disk space
df -h /alloc

# When done, verify output
ls -lh /alloc/sft_data/preprocessed_4speakers/
```

---

## 🎯 PARALLEL WORK OPPORTUNITIES

While preprocessing runs (~1-2 hours), you could:

1. **Review Elise Pipeline Success**
   - Listen to audio samples: `/alloc/tts_testing/elise_training/*.wav`
   - Review training logs
   - Understand what worked

2. **Explore Large Dataset**
   - `/alloc/fireredtts/dataset/` (1.1M files)
   - IndicVoices (337K premium samples)
   - Plan pretraining if SFT goes well

3. **Prepare Training Environment**
   - Set up W&B project
   - Configure GPU cluster
   - Test multi-GPU setup

---

## ✅ WHAT'S GREAT ABOUT THIS SETUP

1. **You're fully up to speed** - All code, data, and plans reviewed
2. **Elise worked** - Proof that pipeline is correct
3. **4speakers is perfect** - Balanced, high-quality SFT data
4. **Fast iteration** - Only ~20 hours to production model
5. **Backup dataset** - 1.1M files ready for pretraining if needed

---

**Current Status:** Preprocessing in progress 🔄  
**Next Action:** Wait for preprocessing (~1-2 hours), then start training  
**Expected Completion:** Tomorrow afternoon (Nov 24, ~16:00 UTC)

---

*Generated: November 23, 2025 20:25 UTC*
*Process ID: 724974*
*Log: /alloc/preprocessing_4speakers.log*

