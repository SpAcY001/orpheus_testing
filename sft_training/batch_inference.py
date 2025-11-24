#!/usr/bin/env python3
"""
Batch inference for Orpheus TTS
Process multiple text prompts and generate audio files
"""

import json
from pathlib import Path
from inference import OrpheusTTS
import time

def process_batch(
    input_file: str,
    output_dir: str = "generated_audio",
    checkpoint_path: str = "/alloc/sft_training/checkpoints_4speakers/checkpoint-19480",
    device: str = "cuda"
):
    """
    Process a batch of text prompts
    
    Input file format (JSON):
    [
        {"text": "नमस्ते", "speaker": "Aarvi", "emotion": null},
        {"text": "कैसे हो?", "speaker": "Bittu", "emotion": "laugh"},
        ...
    ]
    """
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)
    
    # Load prompts
    with open(input_file, 'r', encoding='utf-8') as f:
        prompts = json.load(f)
    
    print(f"Loaded {len(prompts)} prompts")
    
    # Initialize model
    print("Loading model...")
    tts = OrpheusTTS(checkpoint_path=checkpoint_path, device=device)
    
    # Process each prompt
    results = []
    for i, prompt in enumerate(prompts):
        print(f"\n[{i+1}/{len(prompts)}] Processing...")
        print(f"  Text: {prompt['text']}")
        print(f"  Speaker: {prompt['speaker']}")
        print(f"  Emotion: {prompt.get('emotion', 'none')}")
        
        # Generate filename
        emotion_tag = f"_{prompt['emotion']}" if prompt.get('emotion') else ""
        filename = f"{i:03d}_{prompt['speaker']}{emotion_tag}.wav"
        output_file = output_path / filename
        
        # Generate audio
        start_time = time.time()
        audio = tts.generate(
            text=prompt['text'],
            speaker=prompt['speaker'],
            emotion=prompt.get('emotion'),
            output_path=str(output_file)
        )
        generation_time = time.time() - start_time
        
        if audio is not None:
            duration = len(audio) / 24000
            results.append({
                "index": i,
                "text": prompt['text'],
                "speaker": prompt['speaker'],
                "emotion": prompt.get('emotion'),
                "file": str(output_file),
                "duration": duration,
                "generation_time": generation_time,
                "success": True
            })
            print(f"  ✅ Saved: {filename} ({duration:.2f}s audio in {generation_time:.2f}s)")
        else:
            results.append({
                "index": i,
                "text": prompt['text'],
                "speaker": prompt['speaker'],
                "emotion": prompt.get('emotion'),
                "file": None,
                "success": False
            })
            print(f"  ❌ Failed")
    
    # Save results
    results_file = output_path / "results.json"
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    # Summary
    successful = sum(1 for r in results if r['success'])
    print(f"\n{'='*50}")
    print(f"Batch processing complete!")
    print(f"  Successful: {successful}/{len(prompts)}")
    print(f"  Output directory: {output_path}")
    print(f"  Results saved to: {results_file}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Batch Orpheus TTS Inference")
    parser.add_argument("--input", type=str, required=True, help="JSON file with prompts")
    parser.add_argument("--output-dir", type=str, default="generated_audio", help="Output directory")
    parser.add_argument("--checkpoint", type=str, default="/alloc/sft_training/checkpoints_4speakers/checkpoint-19480")
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    
    process_batch(
        input_file=args.input,
        output_dir=args.output_dir,
        checkpoint_path=args.checkpoint,
        device=args.device
    )
