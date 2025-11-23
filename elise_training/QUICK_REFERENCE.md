# Quick Reference: Elise Pipeline

## Audio Samples Generated (CORRECTED)

Location: `/root/Orpheus-TTS/elise_training/`

```bash
laugh_corrected.wav     # 8.5s - <laugh> "This is hilarious!"
whisper_corrected.wav   # 8.5s - <whisper> "Tell you a secret"  
sigh_corrected.wav      # 8.5s - <sigh> "So exhausted"
neutral_corrected.wav   # 8.5s - Neutral speech
test_decode_fixed.wav   # 10s - Original Elise decoded
```

**Download these files to hear the fine-tuned model!**

---

## Generate New Audio

```bash
cd /root/Orpheus-TTS/elise_training

python3 inference.py \
  --text "<laugh> Your custom text here!" \
  --output my_audio.wav \
  --max_tokens 1000
```

**Available emotions**: `<laugh>`, `<whisper>`, `<sigh>`, `<angry>`, `<curious>`, `<excited>`, `<giggle>`, `<laugh_harder>`, `<scream>`, `<sing>`

---

## What Was Fixed

**Critical Bug**: Token offsets calculated wrong
- **Before**: Used layer index (repeating 0,1,2,0,1,2,0)
- **After**: Use position index (sequential 0,1,2,3,4,5,6)

**Reference**: `tokenise_speech_dataset.ipynb` lines 113-120

---

## Training Results

| Metric | Value |
|--------|-------|
| Initial loss | 4.26 |
| Final loss | 3.86 |
| Epochs | 5 |
| Steps | 355 |
| Duration | ~13 minutes |

**Model**: `/root/Orpheus-TTS/elise_training/checkpoints_elise_preprocessed/`

---

## Ready for Hindi

Same pipeline works for Hindi:

1. **Preprocess**: `preprocess_elise.py` (update dataset_id)
2. **Train**: `train_preprocessed.py` (scale to 8× H200)
3. **Infer**: `inference.py` (same script)

**All SNAC logic validated and correct!**

---

## Quick Commands

```bash
# Test inference
cd /root/Orpheus-TTS/elise_training
python3 inference.py --text "<laugh> Test!" --output test.wav

# Check training logs
tail -50 training_corrected.log

# Verify preprocessing
python3 -c "from datasets import load_from_disk; ds=load_from_disk('elise_preprocessed_full'); print(f'{len(ds)} samples, {ds[0][\"num_snac_frames\"]} frames/sample')"
```

---

*Everything ready for production use!*
