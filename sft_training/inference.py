#!/usr/bin/env python3
"""
Orpheus TTS Inference Script
Generate audio from text using the trained 4speakers SFT model
"""

import os
import sys
import torch
import numpy as np
import soundfile as sf
from pathlib import Path
from typing import Optional, List
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

# Add SNAC to path
sys.path.append('/alloc/tts_testing/elise_training')
from snac import SNAC

# Orpheus special tokens
SOH_TOKEN_ID = 128259
BOS_TOKEN_ID = 128000
EOT_TOKEN_ID = 128009
EOH_TOKEN_ID = 128260
SOA_TOKEN_ID = 128261
SOS_TOKEN_ID = 128257
EOS_TOKEN_ID = 128258
SNAC_OFFSET = 128266
SNAC_MIN = 128266
SNAC_MAX = 156937

SAMPLE_RATE = 24000

class OnlyAudioAfterSOS(LogitsProcessor):
    """Constrain generation to audio tokens after SOS"""
    def __init__(self, sos_id=SOS_TOKEN_ID, offset=SNAC_OFFSET, max_id=SNAC_MAX, eos_id=EOS_TOKEN_ID):
        self.sos_id = sos_id
        self.offset = offset
        self.max_id = max_id
        self.eos_id = eos_id
    
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        seen_sos = (input_ids == self.sos_id).any(dim=1)
        if not seen_sos.any():
            return scores
        
        mask = torch.full_like(scores, float("-inf"))
        mask[:, self.offset:self.max_id+1] = 0  # Allow SNAC codes
        mask[:, self.eos_id] = 0                # Allow EOS
        
        scores = torch.where(seen_sos.unsqueeze(1), scores + mask, scores)
        return scores


class OrpheusTTS:
    def __init__(
        self, 
        checkpoint_path: str = "/alloc/sft_training/checkpoints_4speakers/checkpoint-19480",
        device: str = "cuda",
        use_hf_model: bool = False,
        hf_model_id: Optional[str] = None
    ):
        """
        Initialize Orpheus TTS
        
        Args:
            checkpoint_path: Path to local checkpoint (default: final 4speakers checkpoint)
            device: Device to run on
            use_hf_model: Whether to load from HuggingFace instead of local
            hf_model_id: HuggingFace model ID if use_hf_model=True
        """
        self.device = device
        
        # Load model and tokenizer
        if use_hf_model and hf_model_id:
            print(f"Loading model from HuggingFace: {hf_model_id}")
            model_path = hf_model_id
        else:
            print(f"Loading model from: {checkpoint_path}")
            model_path = checkpoint_path
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            trust_remote_code=True,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
            device_map="auto"
        )
        self.model.eval()
        
        # Load SNAC decoder
        print("Loading SNAC decoder...")
        self.snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(device)
        
        print("✅ Model loaded and ready!")
    
    def decode_snac_tokens(self, tokens: List[int]) -> Optional[np.ndarray]:
        """Decode SNAC tokens to audio"""
        # Filter for actual SNAC tokens only
        snac_tokens = [t for t in tokens if SNAC_MIN <= t <= SNAC_MAX]
        
        if len(snac_tokens) == 0:
            print("No SNAC tokens found")
            return None
        
        # SNAC tokens come in groups of 7 per frame
        num_frames = len(snac_tokens) // 7
        
        if num_frames == 0:
            print(f"Not enough tokens for a complete frame (need 7, got {len(snac_tokens)})")
            return None
        
        # Truncate to complete frames
        snac_tokens = snac_tokens[:num_frames * 7]
        print(f"Decoding {num_frames} frames ({len(snac_tokens)} tokens)...")
        
        # Reconstruct codes for 3 layers
        codes_layer0 = []
        codes_layer1 = []
        codes_layer2 = []
        
        for i in range(num_frames):
            base_idx = i * 7
            
            # Extract codes using modulo 4096 as per training
            codes_layer0.append((snac_tokens[base_idx] - SNAC_OFFSET) % 4096)
            codes_layer1.append((snac_tokens[base_idx + 1] - SNAC_OFFSET) % 4096)
            codes_layer2.append((snac_tokens[base_idx + 2] - SNAC_OFFSET) % 4096)
            codes_layer2.append((snac_tokens[base_idx + 3] - SNAC_OFFSET) % 4096)
            codes_layer1.append((snac_tokens[base_idx + 4] - SNAC_OFFSET) % 4096)
            codes_layer2.append((snac_tokens[base_idx + 5] - SNAC_OFFSET) % 4096)
            codes_layer2.append((snac_tokens[base_idx + 6] - SNAC_OFFSET) % 4096)
        
        # Convert to tensors
        try:
            codes = [
                torch.tensor(codes_layer0, dtype=torch.int32).unsqueeze(0).to(self.device),
                torch.tensor(codes_layer1, dtype=torch.int32).unsqueeze(0).to(self.device),
                torch.tensor(codes_layer2, dtype=torch.int32).unsqueeze(0).to(self.device)
            ]
            
            # Decode to audio
            with torch.no_grad():
                audio = self.snac_model.decode(codes)
            
            # Convert to numpy
            audio_np = audio.squeeze().cpu().numpy()
            
            # Skip first 2048 samples (decoder warm-up)
            if len(audio_np) > 2048:
                audio_np = audio_np[2048:]
            
            return audio_np
            
        except Exception as e:
            print(f"Decode error: {e}")
            return None
    
    def generate(
        self,
        text: str,
        speaker: str = "Aarvi",
        emotion: Optional[str] = None,
        max_new_tokens: int = 4096,
        min_new_tokens: int = 28,
        temperature: float = 0.7,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
        output_path: Optional[str] = None
    ) -> Optional[np.ndarray]:
        """
        Generate audio from text
        
        Args:
            text: Text to speak
            speaker: Speaker name (Aarvi, Asha, Bittu, Mira)
            emotion: Optional emotion tag (laugh, excited)
            max_new_tokens: Maximum tokens to generate
            min_new_tokens: Minimum tokens to generate
            temperature: Sampling temperature
            top_p: Nucleus sampling threshold
            repetition_penalty: Repetition penalty
            output_path: Optional path to save audio
        
        Returns:
            Audio array or None if generation failed
        """
        # Format prompt - MUST match training format exactly!
        # Training uses "Aarvi:" NOT "<Aarvi>:"
        if emotion:
            prompt = f"{speaker}: <{emotion}> {text}"
        else:
            prompt = f"{speaker}: {text}"
        
        print(f"Prompt: {prompt}")
        
        # Tokenize prompt (without special tokens)
        text_tokens = self.tokenizer.encode(prompt, add_special_tokens=False)
        
        # Build Orpheus input sequence: SOH + BOS + text + EOT + EOH + SOA + SOS
        prefix = [SOH_TOKEN_ID, BOS_TOKEN_ID] + text_tokens + [EOT_TOKEN_ID, EOH_TOKEN_ID, SOA_TOKEN_ID, SOS_TOKEN_ID]
        input_ids = torch.tensor(prefix, dtype=torch.long).unsqueeze(0).to(self.device)
        
        # Create attention mask
        attention_mask = torch.ones_like(input_ids)
        
        # Use OnlyAudioAfterSOS to prevent text tokens after SOS
        processors = LogitsProcessorList([OnlyAudioAfterSOS()])
        
        print(f"Generating audio tokens...")
        
        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
                repetition_penalty=repetition_penalty,
                temperature=temperature,
                top_p=top_p,
                do_sample=True,
                eos_token_id=EOS_TOKEN_ID,
                pad_token_id=self.tokenizer.pad_token_id,
                logits_processor=processors,
                use_cache=True
            )
        
        # Decode to audio
        generated_tokens = outputs[0].cpu().tolist()
        
        # Count tokens
        total_tokens = len(generated_tokens)
        snac_count = sum(1 for t in generated_tokens if SNAC_MIN <= t <= SNAC_MAX)
        print(f"Generated {total_tokens} total tokens, {snac_count} SNAC tokens")
        
        audio_np = self.decode_snac_tokens(generated_tokens)
        
        if audio_np is not None and len(audio_np) > 0:
            duration = len(audio_np) / SAMPLE_RATE
            print(f"✅ Generated {duration:.2f}s of audio")
            
            if output_path:
                sf.write(output_path, audio_np, SAMPLE_RATE)
                print(f"Saved to: {output_path}")
            
            return audio_np
        else:
            print("❌ Failed to generate audio")
            return None


def main():
    """Example usage"""
    import argparse
    
    parser = argparse.ArgumentParser(description="Orpheus TTS Inference")
    parser.add_argument("--text", type=str, required=True, help="Text to speak")
    parser.add_argument("--speaker", type=str, default="Aarvi", choices=["Aarvi", "Asha", "Bittu", "Mira"])
    parser.add_argument("--emotion", type=str, choices=["laugh", "excited"], help="Optional emotion")
    parser.add_argument("--output", type=str, default="output.wav", help="Output audio file")
    parser.add_argument("--checkpoint", type=str, default="/alloc/sft_training/checkpoints_4speakers/checkpoint-19480")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--device", type=str, default="cuda")
    
    args = parser.parse_args()
    
    # Initialize model
    tts = OrpheusTTS(checkpoint_path=args.checkpoint, device=args.device)
    
    # Generate audio
    audio = tts.generate(
        text=args.text,
        speaker=args.speaker,
        emotion=args.emotion,
        temperature=args.temperature,
        top_p=args.top_p,
        output_path=args.output
    )
    
    if audio is not None:
        print(f"\n🎵 Audio saved to: {args.output}")
        print(f"Duration: {len(audio)/SAMPLE_RATE:.2f}s")
    else:
        print("\n❌ Generation failed")


if __name__ == "__main__":
    main()
