"""
Training Callbacks for Orpheus TTS
Includes W&B logging and sample generation during evaluation
"""

import os
import torch
import wandb
import soundfile as sf
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional
from transformers import TrainerCallback, TrainerState, TrainerControl, TrainingArguments


@dataclass
class SampleGenConfig:
    """Configuration for sample generation during evaluation"""
    every_n_evals: int = 1  # Generate samples every N evaluations
    num_samples: int = 3  # Number of samples to generate
    max_new_tokens: int = 4096  # Max audio length
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 0  # 0 = disabled
    seed: int = 1234
    decode_audio: bool = False  # Set to True when SNAC decoder is available
    sample_rate: int = 24000


class RankZeroWandBInit:
    """Initialize W&B only on rank 0 process"""
    
    def __init__(self, project: str = "orpheus-train", run_name: str = "run"):
        self.project = project
        self.run_name = run_name
        self.active = False
        
    def maybe_init(self):
        """Initialize W&B if rank 0 and not already initialized"""
        rank = int(os.environ.get("RANK", "0"))
        
        if rank == 0:
            # Check if already initialized
            if wandb.run is None:
                wandb.init(
                    project=self.project,
                    name=self.run_name,
                    config={}
                )
                self.active = True
                print(f"✅ W&B initialized: {self.project}/{self.run_name}")
            else:
                self.active = True
                print(f"✅ W&B already initialized: {wandb.run.project}/{wandb.run.name}")
        else:
            print(f"⏭️  Rank {rank}: Skipping W&B initialization (rank 0 only)")


class SampleGenerationCallback(TrainerCallback):
    """Generate audio samples during evaluation"""
    
    def __init__(
        self,
        tokenizer,
        eos_token_ids: List[int],
        sample_gen_cfg: Optional[SampleGenConfig] = None,
        sample_prompts: Optional[List[str]] = None
    ):
        self.tokenizer = tokenizer
        self.eos_token_ids = eos_token_ids
        self.cfg = sample_gen_cfg or SampleGenConfig()
        self.sample_prompts = sample_prompts or []
        self.eval_count = 0
        
    def on_evaluate(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        model,
        **kwargs
    ):
        """Generate samples after evaluation"""
        self.eval_count += 1
        
        # Only generate on configured evaluation intervals
        if self.eval_count % self.cfg.every_n_evals != 0:
            return control
        
        # Only run on rank 0
        if int(os.environ.get("RANK", "0")) != 0:
            return control
        
        if not self.sample_prompts:
            print("⏭️  No sample prompts configured, skipping generation")
            return control
        
        print(f"\n{'='*60}")
        print(f"🎵 Generating {min(self.cfg.num_samples, len(self.sample_prompts))} audio samples...")
        print(f"{'='*60}\n")
        
        model.eval()
        
        with torch.no_grad():
            for i, prompt in enumerate(self.sample_prompts[:self.cfg.num_samples]):
                try:
                    # Tokenize prompt
                    inputs = self.tokenizer(
                        prompt,
                        return_tensors="pt",
                        truncation=True,
                        max_length=512
                    ).to(model.device)
                    
                    # Set seed for reproducibility
                    torch.manual_seed(self.cfg.seed + i)
                    
                    # Generate
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=self.cfg.max_new_tokens,
                        temperature=self.cfg.temperature,
                        top_p=self.cfg.top_p,
                        top_k=self.cfg.top_k if self.cfg.top_k > 0 else None,
                        eos_token_id=self.eos_token_ids,
                        pad_token_id=self.tokenizer.pad_token_id,
                        do_sample=True,
                    )
                    
                    # Decode generated tokens
                    generated_text = self.tokenizer.decode(
                        outputs[0],
                        skip_special_tokens=False
                    )
                    
                    print(f"\n--- Sample {i+1}/{self.cfg.num_samples} ---")
                    print(f"Prompt: {prompt[:100]}...")
                    print(f"Generated length: {len(outputs[0])} tokens")
                    print(f"Generated (first 500 chars): {generated_text[:500]}...")
                    
                    # Log to W&B
                    if wandb.run is not None:
                        log_dict = {
                            f"sample_{i+1}_prompt": prompt,
                            f"sample_{i+1}_length": len(outputs[0]),
                            f"sample_{i+1}_text": generated_text[:1000],
                            "eval_step": state.global_step,
                        }
                        
                        # Decode SNAC codes to audio
                        if self.cfg.decode_audio:
                            try:
                                from snac import SNAC
                                
                                # Load SNAC model if not already loaded
                                if not hasattr(self, 'snac_model'):
                                    print("  Loading SNAC decoder...")
                                    self.snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").eval()
                                    self.snac_model = self.snac_model.to(model.device)
                                
                                # Extract SNAC tokens
                                generated_ids = outputs[0].tolist()
                                SOS_TOKEN = 128257
                                EOS_TOKEN = 128258
                                SNAC_OFFSET = 128266
                                
                                if SOS_TOKEN in generated_ids:
                                    sos_idx = generated_ids.index(SOS_TOKEN)
                                    if EOS_TOKEN in generated_ids[sos_idx:]:
                                        eos_idx = generated_ids.index(EOS_TOKEN, sos_idx)
                                        snac_tokens = generated_ids[sos_idx+1:eos_idx]
                                    else:
                                        snac_tokens = generated_ids[sos_idx+1:]
                                    
                                    if len(snac_tokens) >= 7:
                                        # Decode to audio using turn_token_into_id logic
                                        multiframe = []
                                        for idx, token_id in enumerate(snac_tokens):
                                            if token_id >= SNAC_OFFSET:
                                                code = token_id - SNAC_OFFSET - ((idx % 7) * 4096)
                                                multiframe.append(code)
                                        
                                        num_frames = len(multiframe) // 7
                                        frame = multiframe[:num_frames * 7]
                                        
                                        codes_0, codes_1, codes_2 = [], [], []
                                        for j in range(num_frames):
                                            idx = 7 * j
                                            codes_0.append(frame[idx])
                                            codes_1.extend([frame[idx+1], frame[idx+4]])
                                            codes_2.extend([frame[idx+2], frame[idx+3], frame[idx+5], frame[idx+6]])
                                        
                                        codes_list = [
                                            torch.tensor(codes_0, dtype=torch.int32).unsqueeze(0).to(model.device),
                                            torch.tensor(codes_1, dtype=torch.int32).unsqueeze(0).to(model.device),
                                            torch.tensor(codes_2, dtype=torch.int32).unsqueeze(0).to(model.device),
                                        ]
                                        
                                        with torch.inference_mode():
                                            audio_tensor = self.snac_model.decode(codes_list)
                                        
                                        audio = audio_tensor.detach().cpu().squeeze().numpy()
                                        # Skip first 2048 samples as per decoder
                                        audio = audio[2048:]
                                        
                                        # Save audio locally
                                        audio_path = f"sample_{i+1}_step_{state.global_step}.wav"
                                        sf.write(audio_path, audio, self.cfg.sample_rate)
                                        
                                        # Log to W&B
                                        log_dict[f"sample_{i+1}_audio"] = wandb.Audio(
                                            audio, 
                                            sample_rate=self.cfg.sample_rate,
                                            caption=prompt
                                        )
                                        
                                        print(f"  ✅ Audio decoded and logged to W&B: {len(audio)/self.cfg.sample_rate:.2f}s")
                            
                            except Exception as e:
                                print(f"  ⚠️  Audio decoding failed: {e}")
                        
                        wandb.log(log_dict)
                    
                except Exception as e:
                    print(f"❌ Error generating sample {i+1}: {e}")
                    continue
        
        print(f"\n{'='*60}")
        print(f"✅ Sample generation complete")
        print(f"{'='*60}\n")
        
        model.train()
        return control


class TrainingProgressCallback(TrainerCallback):
    """Log training progress and stats"""
    
    def on_log(
        self,
        args: TrainingArguments,
        state: TrainerState,
        control: TrainerControl,
        logs=None,
        **kwargs
    ):
        """Enhanced logging with progress tracking"""
        if int(os.environ.get("RANK", "0")) != 0:
            return control
        
        if logs:
            step = state.global_step
            max_steps = state.max_steps
            
            # Calculate progress
            if max_steps > 0:
                progress = (step / max_steps) * 100
                # Handle both loss and eval_loss
                loss_val = logs.get('loss') or logs.get('eval_loss')
                if loss_val is not None:
                    print(f"📊 Step {step}/{max_steps} ({progress:.1f}%) | Loss: {loss_val:.4f}")
                else:
                    print(f"📊 Step {step}/{max_steps} ({progress:.1f}%)")
            
        return control


def build_callbacks(
    tokenizer,
    eos_token_ids: List[int],
    sample_gen_cfg: Optional[SampleGenConfig] = None,
    sample_prompts: Optional[List[str]] = None
) -> List[TrainerCallback]:
    """Build all training callbacks"""
    callbacks = [TrainingProgressCallback()]
    
    # Add sample generation callback if configured
    if sample_gen_cfg and sample_gen_cfg.every_n_evals > 0:
        callbacks.append(
            SampleGenerationCallback(
                tokenizer=tokenizer,
                eos_token_ids=eos_token_ids,
                sample_gen_cfg=sample_gen_cfg,
                sample_prompts=sample_prompts
            )
        )
        print(f"✅ Sample generation callback enabled (every {sample_gen_cfg.every_n_evals} evals)")
    
    return callbacks

