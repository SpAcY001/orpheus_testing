# Orpheus TTS Inference Guide

## Quick Start

### Single Generation
```bash
python inference.py \
  --text "नमस्ते, मैं आपकी कैसे मदद कर सकती हूँ?" \
  --speaker Aarvi \
  --output output.wav
```

### With Emotion
```bash
python inference.py \
  --text "यह तो बहुत मज़ेदार है!" \
  --speaker Bittu \
  --emotion laugh \
  --output funny.wav
```

## Available Options

### Speakers
- `Aarvi` - Female voice 1
- `Asha` - Female voice 2  
- `Bittu` - Male voice 1
- `Mira` - Female voice 3

### Emotions
- `laugh` - Laughing/humorous tone
- `excited` - Enthusiastic/energetic tone
- (none) - Neutral tone

### Generation Parameters
- `--temperature` (default: 0.7) - Lower = more conservative, Higher = more varied
- `--top_p` (default: 0.9) - Nucleus sampling threshold
- `--checkpoint` - Path to model checkpoint (default: checkpoint-19480)

## Batch Processing

Create a JSON file with prompts:
```json
[
  {"text": "नमस्ते", "speaker": "Aarvi", "emotion": null},
  {"text": "कैसे हो?", "speaker": "Bittu", "emotion": "laugh"}
]
```

Then run:
```bash
python batch_inference.py --input prompts.json --output-dir outputs/
```

## Interactive Demo

```bash
python interactive_demo.py
```

Commands in interactive mode:
- `/speaker <name>` - Change speaker
- `/emotion <type>` - Set emotion (laugh, excited, none)
- `/save <filename>` - Save last generated audio
- `/quit` - Exit

## Python API

```python
from inference import OrpheusTTS

# Initialize
tts = OrpheusTTS(checkpoint_path="/path/to/checkpoint")

# Generate
audio = tts.generate(
    text="आपका स्वागत है",
    speaker="Aarvi",
    emotion="excited",
    output_path="welcome.wav"
)
```

## Using HuggingFace Model

If you've uploaded to HuggingFace:
```python
tts = OrpheusTTS(
    use_hf_model=True,
    hf_model_id="redsky17/orpheus_4speakers_sft"
)
```

## Performance Notes

- First generation is slower due to model loading (~10s on GPU)
- Subsequent generations: ~2-5 seconds for typical sentences
- GPU recommended for real-time inference
- Batch processing is more efficient than individual calls

## Troubleshooting

### Out of Memory
- Reduce `max_new_tokens` (default: 4096)
- Use CPU inference with `--device cpu` (slower)

### Poor Quality
- Try adjusting temperature (0.5-0.9 range)
- Ensure text is properly formatted in Devanagari
- Check speaker/emotion combination matches training data

### No Audio Output
- Check SNAC token generation in logs
- Verify checkpoint path is correct
- Ensure CUDA is available for GPU inference
