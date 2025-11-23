# Elise Fine-tuning Pipeline for Orpheus TTS

This directory contains a complete pipeline for fine-tuning Orpheus TTS on the MrDragonFox/Elise dataset (3 hours, 1,195 samples, 46 emotion tags).

## 🎯 Purpose

Validate the entire training pipeline before scaling to 3k hours of Hindi data:
- ✅ Tokenization with 46 emotion tags
- ✅ Model embedding resizing
- ✅ Full fine-tuning (not LoRA)
- ✅ W&B logging and callbacks
- ✅ Sample generation during evaluation

## 📁 Project Structure

```
elise_training/
├── README.md                  # This file
├── elise_constants.py         # 46 emotion tags + SNAC config
├── data_collator.py           # Dynamic padding collator
├── callbacks.py               # W&B logging + sample generation
├── train_elise.py             # Main training script
├── config_elise.yaml          # Training configuration
├── validate_dataset.py        # Dataset validation script
└── smoke_test.sh              # Quick smoke test (1 epoch subset)
```

## 🚀 Quick Start

### 1. Validate Dataset

```bash
cd /root/Orpheus-TTS/elise_training
python3 validate_dataset.py
```

Expected output:
- ✅ 1,195 samples loaded
- ✅ 46 unique emotion tags found
- ✅ No corrupted samples

### 2. Run Smoke Test (5 minutes)

Test the entire pipeline with 50 samples, 1 epoch:

```bash
bash smoke_test.sh
```

This will:
- Load and extend tokenizer (+ 28,718 tokens)
- Resize model embeddings
- Train for 1 epoch on 50 samples
- Generate 3 sample outputs
- Log to W&B

### 3. Run Full Training (2-3 hours on 1× H200)

```bash
python3 train_elise.py --config config_elise.yaml
```

Training stats:
- **Dataset**: 1,195 samples → 1,135 train / 60 eval
- **Batch size**: 16 (2 per device × 8 grad accum)
- **Epochs**: 10
- **Steps**: ~710 total (~71 per epoch)
- **Checkpoints**: Every 50 steps (keep last 3)
- **Evaluation**: Every 50 steps with sample generation
- **Duration**: ~2-3 hours on 1× H200 GPU

## 🔧 Configuration

Edit `config_elise.yaml` to adjust:

```yaml
# Batch size (adjust for your GPU)
per_device_train_batch_size: 2
gradient_accumulation_steps: 8

# Learning rate
learning_rate: 5.0e-5

# Checkpointing
save_steps: 50
eval_steps: 50

# W&B logging
wandb:
  project: "orpheus-elise-finetune"
  run_name: "elise-full-10ep-h200"
```

## 🎵 Sample Generation

During evaluation, the model generates audio samples from test prompts (see `config_elise.yaml`):

```yaml
sample_prompts:
  - "<laughs> This is absolutely hilarious!"
  - "<whispers> I need to tell you a secret."
  - "<sighs> I'm so tired of this."
  # ... more prompts
```

Outputs are logged to W&B with:
- Prompt text
- Generated token length
- Generated text (first 1000 chars)

## 📊 Monitoring Training

### W&B Dashboard

Training metrics logged to W&B:
- `loss`: Training loss per step
- `eval_loss`: Validation loss
- `sample_*`: Generated samples during eval
- `learning_rate`: LR schedule

### Console Output

```
📊 Step 50/710 (7.0%) | Loss: 2.3456
🎵 Generating 5 audio samples...
--- Sample 1/5 ---
Prompt: <laughs> This is absolutely hilarious!
Generated length: 1024 tokens
```

## ⚠️ Critical Notes

### 1. Tokenization is Key!

The training script extends the tokenizer with:
- **28,672 SNAC tokens** (7 codebooks × 4096)
- **46 Elise emotion tags**
- **Total: 28,718 new tokens**

This prevents the input_ids mismatch that caused gibberish in previous attempts.

### 2. Emotion Tags

All 46 Elise emotions are configured in `elise_constants.py`:
```python
ALL_ELISE_EMOTION_TAGS = [
    "<Chuckle>", "<laughs>", "<whispers>", "<sighs>",
    "<giggles>", "<gasps>", "<coughs>", ...
]
```

Each emotion tag is validated to be a **single token** after adding to tokenizer.

### 3. Dataset Format

Elise dataset format:
- **Columns**: `['audio', 'text']`
- **Samples**: 1,195 total
- **Emotions**: 328 samples (27.4%) have emotion tags
- **Most common**: `<laughs>` (14.1%), `<sighs>` (6.5%), `<giggles>` (3.2%)

## 🔍 Troubleshooting

### Issue: "Input IDs mismatch" or gibberish output

**Cause**: Tokenizer vocabulary doesn't match model embeddings.

**Solution**: The training script automatically:
1. Extends tokenizer with SNAC + emotion tokens
2. Resizes model embeddings to match
3. Validates all emotion tags are single tokens

### Issue: Out of memory

**Solution**: Reduce batch size in config:
```yaml
per_device_train_batch_size: 1  # Reduce from 2
gradient_accumulation_steps: 16  # Increase to maintain effective batch size
```

### Issue: W&B login required

**Solution**: Already logged in! Check with:
```bash
python3 -c "from huggingface_hub import whoami; print(whoami())"
```

## 📈 Next Steps After Elise

Once Elise training is validated:

1. **Confirm results**:
   - Check W&B for loss curves
   - Review generated samples
   - Verify emotion handling works

2. **Scale to Hindi dataset**:
   - Modify for 3k hours dataset
   - Adapt for 8× H200 GPUs (multi-node)
   - Update batch size and distributed training
   - Keep tokenization logic identical

3. **Pretraining**:
   - After SFT validation, move to pretraining
   - Use validated tokenization + training setup

## 📝 Dataset Statistics

From validation script:

```
Total samples: 1,195
Samples with emotions: 328 (27.4%)
Samples without emotions: 867 (72.6%)
Unique emotion tags: 46
Total emotion occurrences: 360

Top emotions:
1. <laughs> - 168 occurrences (14.1%)
2. <sighs> - 78 occurrences (6.5%)
3. <giggles> - 38 occurrences (3.2%)
```

## 🎓 Key Learnings

1. **Tokenizer extension is critical** - Must add SNAC + emotion tokens
2. **Model embedding resize** - Must match extended tokenizer
3. **Single token validation** - Each emotion must be 1 token
4. **W&B callbacks** - Essential for monitoring long training runs
5. **Sample generation** - Validates model learning during training

---

**Ready to train!** Start with the smoke test, then run full training. Good luck! 🚀

