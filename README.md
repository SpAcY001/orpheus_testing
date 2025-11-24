# Orpheus Hindi TTS - 4 Speakers

This repository contains the complete pipeline for training and inference of the Orpheus Hindi TTS model with 4 speaker voices.

## Model Available on Hugging Face

🤗 **Model**: [BayAreaBoys/orpheus-hindi-4speakers](https://huggingface.co/BayAreaBoys/orpheus-hindi-4speakers)

## Features

- 4 distinct Hindi speakers (Aarvi, Asha, Bittu, Mira)
- Emotion support (laugh, excited)
- Based on `canopylabs/3b-hi-pretrain-research_release`
- SNAC 24kHz audio codec
- ~200 hours of training data

## Quick Start

### Installation

```bash
pip install transformers torch soundfile
```

### Inference

```bash
cd sft_training
python inference.py \
  --text "नमस्ते, मैं आपकी कैसे मदद कर सकती हूँ?" \
  --speaker Aarvi \
  --output output.wav
```

### Batch Processing

```bash
python batch_inference.py --input test_prompts.json --output-dir outputs/
```

### Interactive Demo

```bash
python interactive_demo.py
```

## Repository Structure

```
├── sft_training/
│   ├── inference.py              # Core inference script
│   ├── batch_inference.py        # Batch processing
│   ├── interactive_demo.py       # Interactive CLI
│   ├── INFERENCE_README.md       # Detailed inference guide
│   ├── callbacks_with_audio.py   # Training callbacks
│   ├── config_4speakers.yaml     # Training configuration
│   ├── preprocess_from_parquet.py # Data preprocessing
│   └── checkpoints_4speakers/    # Model checkpoints
│
├── tts_testing/
│   ├── finetune/
│   │   └── train.py              # Training script
│   └── elise_training/           # Reference implementation
│
└── docs/
    ├── QUICKSTART.md
    ├── SFT_PIPELINE_PLAN.md
    └── STATUS_REPORT.md
```

## Training Details

- **Hardware**: 8× NVIDIA H100 GPUs
- **Training Time**: ~10 epochs
- **Batch Size**: Effective 64
- **Mixed Precision**: FP16
- **Framework**: HuggingFace Transformers

## Datasets

- **Preprocessed**: [redsky17/4speakers_preprocessed](https://huggingface.co/datasets/redsky17/4speakers_preprocessed) (private)
- **Source**: 4speakers_conversational dataset

## Team

Developed by the [BayAreaBoys](https://huggingface.co/BayAreaBoys) team.

## License

This model inherits the license from the base model. Please check the original model's license for usage terms.

## Citation

```bibtex
@model{orpheus-hindi-4speakers,
  author = {BayAreaBoys},
  title = {Orpheus Hindi TTS - 4 Speakers SFT Model},
  year = {2024},
  publisher = {Hugging Face}
}
```