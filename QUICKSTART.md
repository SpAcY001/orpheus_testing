# 🚀 4Speakers SFT - Quick Reference

## ✅ What's Done

### 1. Dataset Downloaded ✅
- **Location:** `/alloc/sft_data/dataset`
- **Size:** 131,218 samples, 137 hours
- **4 Speakers:** Aarvi, Asha, Bittu, Mira  
- **5 Styles:** humorous, enthusiastic, casual, professional, friendly

### 2. Preprocessing Started 🔄
- **Script:** `/alloc/preprocess_4speakers_sft.py`
- **Running in background:** Check progress with `cat /root/.cursor/projects/alloc/terminals/1.txt`
- **ETA:** ~1-2 hours
- **Output:** `/alloc/sft_data/preprocessed_4speakers/`

---

## 📊 Quick Stats

| Metric | Value |
|--------|-------|
| Total Samples | 131,218 |
| Total Duration | 137.10 hours |
| Speakers | 4 (balanced) |
| Styles | 5 (balanced) |
| Languages | Hindi + Hinglish + English |
| Avg Duration | 3.76 sec/sample |

---

## 🔄 Check Preprocessing Progress

```bash
# Watch live progress
tail -f /root/.cursor/projects/alloc/terminals/1.txt

# OR check log file
tail -f /alloc/preprocessing_4speakers.log

# Check if still running
ps aux | grep preprocess
```

---

## 🎯 Next Steps (After Preprocessing)

### 1. Verify Preprocessed Data
```bash
python3 -c "
from datasets import load_from_disk
ds = load_from_disk('/alloc/sft_data/preprocessed_4speakers')
print(f'Train: {len(ds[\"train\"]):,} samples')
print(f'Val: {len(ds[\"validation\"]):,} samples')
print(f'Example: {ds[\"train\"][0]}')
"
```

### 2. Create Training Config
```bash
cd /alloc/tts_testing/finetune
cp config.yaml config_4speakers_sft.yaml

# Edit the config:
# - dataset_path: /alloc/sft_data/preprocessed_4speakers
# - output_dir: /alloc/sft_data/checkpoints_4speakers
# - num_train_epochs: 3
# - per_device_train_batch_size: 2
# - learning_rate: 2e-5
```

### 3. Start Training
```bash
# Multi-GPU (8x H200)
cd /alloc/tts_testing/finetune
torchrun --nproc_per_node=8 train.py --config config_4speakers_sft.yaml

# Single GPU (testing)
python3 train.py --config config_4speakers_sft.yaml
```

---

## 📁 File Locations

```
/alloc/
├── SFT_PIPELINE_PLAN.md          # Complete plan
├── QUICKSTART.md                 # This file
├── preprocess_4speakers_sft.py   # Preprocessing script
├── preprocessing_4speakers.log   # Preprocessing log
│
├── sft_data/
│   ├── dataset/                  # ✅ Raw HF dataset
│   └── preprocessed_4speakers/   # 🔄 Being created
│
├── tts_testing/                  # Your Orpheus repo
│   └── finetune/                 # Training scripts
│
└── fireredtts/dataset/           # Large dataset (1.1M files)
```

---

## 🎓 Key Learnings from Elise Pipeline

1. **Position-based SNAC offsets** (not layer-based!) ✅
2. **50 epochs needed** for small datasets (1.2K samples)
3. **3 epochs sufficient** for larger datasets (130K samples)
4. **Round-trip validation** confirms tokenization correctness
5. **W&B audio logging** tracks quality improvement

---

## ⚡ Expected Timeline

| Phase | Duration | Status |
|-------|----------|--------|
| Download | 1 min | ✅ DONE |
| Preprocess | 1-2 hours | 🔄 RUNNING |
| Training (3 epochs) | 12-15 hours | ⏳ NEXT |
| Evaluation | 1-2 hours | ⏳ AFTER |
| **TOTAL** | **~15-20 hours** | 🎯 |

---

## 🔥 Why This Will Work

1. ✅ **137 hours** of high-quality data (way more than Elise's 20 mins)
2. ✅ **Proven pipeline** (Elise 50-epoch success)
3. ✅ **Correct tokenization** (position-based SNAC)
4. ✅ **Strong base model** (Orpheus pretrained on Hindi)
5. ✅ **Balanced dataset** (4 speakers, 5 styles)

**Expected Result:**
→ **Production-quality conversational Hindi TTS with emotional expression**

---

## 📞 Useful Commands

```bash
# Check GPU usage
nvidia-smi

# Monitor preprocessing
tail -f /root/.cursor/projects/alloc/terminals/1.txt

# Check disk space
df -h /alloc

# Count preprocessed files (when done)
ls -lh /alloc/sft_data/preprocessed_4speakers/

# Test SNAC (verify tokenization)
python3 -c "
from snac import SNAC
model = SNAC.from_pretrained('hubertsiuzdak/snac_24khz')
print('✅ SNAC working')
"
```

---

**Current Status:** Preprocessing in progress 🔄  
**Next Action:** Wait for preprocessing to complete (~1-2 hours)  
**Then:** Configure and start training!

---

*Generated: November 23, 2025*

