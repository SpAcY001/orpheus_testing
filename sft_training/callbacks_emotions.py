"""
W&B Callbacks with AUDIO LOGGING for Emotion Training
Based on successful callbacks_with_audio.py from 4speakers training

Updated prompts to match training data format:
- "Speaker: <emotion> text" (NOT "<Speaker>: <emotion> text")
"""

import os
import torch
import wandb
from transformers import TrainerCallback, LogitsProcessor, LogitsProcessorList
import numpy as np
import wave

# Add SNAC to path
import sys
sys.path.append('/alloc/tts_testing/elise_training')
from snac import SNAC

SNAC_OFFSET = 128266
SAMPLE_RATE = 24000


class OnlyAudioAfterSOS(LogitsProcessor):
    """
    CRITICAL: Prevents text token generation after SOS (Start-of-Speech).
    Once model generates SOS (128257), restrict next tokens to:
    - SNAC audio codes: 128266 to 156937 (base) or higher with emotion tokens
    - End-of-Speech (EOS): 128258
    """
    def __init__(self, sos_id=128257, offset=128266, max_id=185631, eos_id=128258):
        self.sos_id = sos_id
        self.offset = offset
        self.max_id = max_id  # Extended to include emotion tokens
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


class AudioGenerationCallback(TrainerCallback):
    """Generate and log audio samples to W&B during training"""
    
    def __init__(self, test_prompts=None, snac_model=None, tokenizer=None, model=None):
        super().__init__()
        
        # Test prompts matching training data format
        # Format: "Speaker: <emotion> text" (no angle brackets around speaker)
        self.test_prompts = test_prompts or [
            "Aarvi: <laugh> यह तो बहुत मज़ेदार है!",
            "Aarvi: आज मुझे बहुत अच्छा लग रहा है।",
            "Asha: <excited> क्या शानदार खबर है!",
            "Asha: मुझे लगता है यह सही निर्णय है।",
            "Bittu: <laugh> वाह, यह तो कमाल है!",
            "Bittu: कृपया मुझे इसके बारे में और बताइए।",
            "Mira: <excited> मैं इसके लिए बहुत उत्साहित हूँ!",
            "Mira: <giggle> धन्यवाद, यह बहुत उपयोगी है।"
        ]
        
        # Load SNAC decoder
        if snac_model is None:
            self.snac_device = 'cuda' if torch.cuda.is_available() else 'cpu'
            self.snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval().to(self.snac_device)
        else:
            self.snac_model = snac_model
            self.snac_device = next(snac_model.parameters()).device
        
        self.generation_step = 0
        self.tokenizer = tokenizer
        self.model_ref = model
    
    def decode_snac_tokens(self, tokens):
        """Decode SNAC tokens to audio"""
        SNAC_MIN = 128266
        SNAC_MAX = 156937
        
        snac_tokens = [t for t in tokens if SNAC_MIN <= t <= SNAC_MAX]
        
        if len(snac_tokens) == 0:
            print(f"  No valid SNAC tokens found")
            return None
        
        num_frames = len(snac_tokens) // 7
        
        if num_frames == 0:
            print(f"  Not enough tokens for a complete frame")
            return None
        
        snac_tokens = snac_tokens[:num_frames * 7]
        
        codes_layer0 = []
        codes_layer1 = []
        codes_layer2 = []
        
        for i in range(num_frames):
            base_idx = i * 7
            codes_layer0.append((snac_tokens[base_idx] - SNAC_OFFSET) % 4096)
            codes_layer1.append((snac_tokens[base_idx + 1] - SNAC_OFFSET) % 4096)
            codes_layer2.append((snac_tokens[base_idx + 2] - SNAC_OFFSET) % 4096)
            codes_layer2.append((snac_tokens[base_idx + 3] - SNAC_OFFSET) % 4096)
            codes_layer1.append((snac_tokens[base_idx + 4] - SNAC_OFFSET) % 4096)
            codes_layer2.append((snac_tokens[base_idx + 5] - SNAC_OFFSET) % 4096)
            codes_layer2.append((snac_tokens[base_idx + 6] - SNAC_OFFSET) % 4096)
        
        try:
            codes = [
                torch.tensor(codes_layer0, dtype=torch.int32).unsqueeze(0).to(self.snac_device),
                torch.tensor(codes_layer1, dtype=torch.int32).unsqueeze(0).to(self.snac_device),
                torch.tensor(codes_layer2, dtype=torch.int32).unsqueeze(0).to(self.snac_device)
            ]
            
            with torch.no_grad():
                audio = self.snac_model.decode(codes)
            
            audio_np = audio.squeeze().cpu().numpy()
            if len(audio_np) > 2048:
                audio_np = audio_np[2048:]
            return audio_np
            
        except Exception as e:
            print(f"Decode error: {e}")
            return None
    
    def save_wav(self, audio_np, filepath):
        """Save audio as WAV file"""
        audio_int16 = np.clip(audio_np * 32767, -32768, 32767).astype(np.int16)
        
        with wave.open(filepath, 'wb') as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            wf.writeframes(audio_int16.tobytes())
    
    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        """Generate audio samples during evaluation"""
        print(f"\n🎵 Generating audio samples (step {state.global_step})...")

        model = self.model_ref or kwargs.get("model")
        tokenizer = self.tokenizer
        if model is None or tokenizer is None:
            print("Audio callback skipped (model/tokenizer missing)")
            return control
        
        audio_files = []
        
        # Orpheus special tokens
        SOH = 128259
        BOS = 128000
        EOT = 128009
        EOH = 128260
        SOA = 128261
        SOS = 128257
        
        for i, prompt in enumerate(self.test_prompts):
            try:
                # Tokenize prompt
                text_tokens = tokenizer.encode(prompt, add_special_tokens=False)
                
                # Build Orpheus input sequence
                prefix = [SOH, BOS] + text_tokens + [EOT, EOH, SOA, SOS]
                input_ids = torch.tensor(prefix, dtype=torch.long).unsqueeze(0).to(model.device)
                attention_mask = torch.ones_like(input_ids)
                
                # Use OnlyAudioAfterSOS constraint
                processors = LogitsProcessorList([OnlyAudioAfterSOS()])
                
                with torch.no_grad():
                    outputs = model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        max_new_tokens=4096,
                        min_new_tokens=28,
                        repetition_penalty=1.1,
                        temperature=0.7,
                        top_p=0.9,
                        do_sample=True,
                        eos_token_id=128258,
                        pad_token_id=tokenizer.pad_token_id,
                        logits_processor=processors,
                        use_cache=True
                    )
                
                generated_tokens = outputs[0].cpu().tolist()
                
                print(f"  Sample {i+1}: Generated {len(generated_tokens)} tokens")
                snac_count = sum(1 for t in generated_tokens if t >= SNAC_OFFSET and t <= 156937)
                print(f"  Sample {i+1}: Found {snac_count} SNAC tokens")
                
                audio_np = self.decode_snac_tokens(generated_tokens)
                
                if audio_np is not None and len(audio_np) > 0:
                    filename = f"sample_{state.global_step}_prompt{i}.wav"
                    filepath = os.path.join(args.output_dir, filename)
                    self.save_wav(audio_np, filepath)
                    
                    duration = len(audio_np) / SAMPLE_RATE
                    max_amp = np.abs(audio_np).max()
                    
                    audio_files.append({
                        'path': filepath,
                        'prompt': prompt,
                        'duration': duration,
                        'max_amplitude': float(max_amp)
                    })
                    
                    print(f"  ✅ Sample {i+1}/{len(self.test_prompts)}: {duration:.2f}s")
                else:
                    print(f"  ⚠️  Sample {i+1}: No audio generated")
                    
            except Exception as e:
                print(f"  ❌ Sample {i+1} error: {e}")
                continue
        
        # Log to W&B
        if len(audio_files) > 0 and wandb.run is not None:
            wandb_audio = []
            for af in audio_files:
                wandb_audio.append(
                    wandb.Audio(
                        af['path'],
                        caption=af['prompt'],
                        sample_rate=SAMPLE_RATE
                    )
                )
            
            wandb.log({
                "generated_audio": wandb_audio,
                "generation_step": state.global_step
            }, step=state.global_step)
            
            print(f"  🎧 Logged {len(audio_files)} audio samples to W&B!")
        
        self.generation_step += 1
        return control

