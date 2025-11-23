"""
Elise Dataset Fine-tuning Script for Orpheus TTS
Handles 46 emotion tags and prevents input_ids mismatch issues
"""

import os
import yaml
import torch
from pathlib import Path
from dataclasses import dataclass
import datasets
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)

from data_collator import OrpheusDataCollator
from callbacks import RankZeroWandBInit, build_callbacks, SampleGenConfig
from elise_constants import (
    ALL_ELISE_EMOTION_TAGS,
    PAD_TOKEN_ID,
    EOS_TOKEN_IDS,
    LABEL_PAD_TOKEN_ID,
    NUM_SNAC_TOKENS,
    NUM_EMOTION_TAGS,
)


def set_hopper_fastpath(tf32=True):
    """Enable TF32 for H200 GPU optimization"""
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


def load_and_extend_tokenizer(model_id: str, hf_token: str = None):
    """
    Load tokenizer and extend with SNAC codes + Elise emotion tags
    CRITICAL: This prevents input_ids mismatch that causes gibberish output
    """
    print(f"\n{'='*60}")
    print(f"📥 Loading tokenizer from: {model_id}")
    print(f"{'='*60}\n")
    
    # Load base tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        trust_remote_code=True,
        token=hf_token
    )
    
    original_vocab_size = len(tokenizer)
    print(f"📊 Original tokenizer vocab size: {original_vocab_size:,}")
    
    # CRITICAL: Add SNAC codes (7 codebooks × 4096 tokens = 28,672 tokens)
    print(f"\n🔧 Adding {NUM_SNAC_TOKENS:,} SNAC audio tokens...")
    snac_tokens = [f"<snac_{i}>" for i in range(NUM_SNAC_TOKENS)]
    num_added_snac = tokenizer.add_tokens(snac_tokens, special_tokens=False)
    print(f"✅ Added {num_added_snac:,} SNAC tokens")
    
    # CRITICAL: Add Elise emotion tags (46 emotions)
    print(f"\n🔧 Adding {NUM_EMOTION_TAGS} Elise emotion special tokens...")
    print("Emotions:", ", ".join(ALL_ELISE_EMOTION_TAGS[:5]), "...", ALL_ELISE_EMOTION_TAGS[-1])
    
    special_tokens_dict = {'additional_special_tokens': ALL_ELISE_EMOTION_TAGS}
    num_added_emotions = tokenizer.add_special_tokens(special_tokens_dict)
    print(f"✅ Added {num_added_emotions} emotion special tokens")
    
    # Set pad token
    tokenizer.pad_token_id = PAD_TOKEN_ID
    
    new_vocab_size = len(tokenizer)
    total_added = new_vocab_size - original_vocab_size
    
    print(f"\n{'='*60}")
    print(f"✅ Tokenizer extended successfully!")
    print(f"📊 Original vocab: {original_vocab_size:,}")
    print(f"📊 New vocab: {new_vocab_size:,}")
    print(f"📊 Total tokens added: {total_added:,} (SNAC: {num_added_snac:,} + Emotions: {num_added_emotions})")
    print(f"{'='*60}\n")
    
    # CRITICAL: Validate all emotion tags are single tokens
    print("🔍 Validating emotion tags are single tokens...")
    for tag in ALL_ELISE_EMOTION_TAGS:
        token_ids = tokenizer.encode(tag, add_special_tokens=False)
        if len(token_ids) != 1:
            raise ValueError(
                f"❌ ERROR: Emotion tag '{tag}' is not a single token! "
                f"Got {len(token_ids)} tokens: {token_ids}"
            )
    print(f"✅ All {NUM_EMOTION_TAGS} emotion tags validated as single tokens\n")
    
    return tokenizer


def prepare_dataset(cfg: dict, tokenizer, hf_token: str = None):
    """Load and prepare Elise dataset"""
    print(f"\n{'='*60}")
    print(f"📥 Loading dataset: {cfg['dataset_repo_id']}")
    print(f"{'='*60}\n")
    
    # Load dataset - remove audio column to avoid decoding issues
    train_ds = load_dataset(
        cfg["dataset_repo_id"],
        split="train",
        token=hf_token
    )
    
    print(f"📊 Total samples: {len(train_ds):,}")
    print(f"📊 Columns: {train_ds.column_names}")
    
    # Remove audio column - we only need text for this training
    if 'audio' in train_ds.column_names:
        train_ds = train_ds.remove_columns(['audio'])
        print(f"📊 Removed audio column (only using text)")
    
    # Create eval split if needed
    if cfg.get("eval_holdout_pct", 0) > 0:
        split = train_ds.train_test_split(
            test_size=cfg["eval_holdout_pct"],
            seed=cfg.get("shuffle_seed", 42)
        )
        train_ds, eval_ds = split["train"], split["test"]
        # Remove audio from eval split too
        if 'audio' in eval_ds.column_names:
            eval_ds = eval_ds.remove_columns(['audio'])
        print(f"📊 Train samples: {len(train_ds):,}")
        print(f"📊 Eval samples: {len(eval_ds):,}")
    else:
        eval_ds = None
        print(f"📊 No evaluation split created")
    
    print(f"{'='*60}\n")
    
    return train_ds, eval_ds


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    args = ap.parse_args()
    
    # Load config
    cfg = yaml.safe_load(open(args.config))
    
    # Enable TF32 for H200
    set_hopper_fastpath(cfg.get("tf32", True))
    
    # Get HF token
    hf_token = os.environ.get('HUGGING_FACE_HUB_TOKEN') or os.environ.get('HF_TOKEN')
    
    # ===== W&B (rank-0 only) =====
    wandb_cfg = cfg.get("wandb", {})
    wz = RankZeroWandBInit(
        project=wandb_cfg.get("project", "orpheus-elise"),
        run_name=wandb_cfg.get("run_name", "run"),
    )
    
    if wandb_cfg.get("enabled", True):
        wz.maybe_init()
    else:
        os.environ["WANDB_DISABLED"] = "true"
        print("⏭️  W&B disabled via config")
    
    # ===== Load and extend tokenizer =====
    tokenizer = load_and_extend_tokenizer(cfg["model_id"], hf_token)
    
    # Save extended tokenizer for reference
    os.makedirs(cfg["output_dir"], exist_ok=True)
    tokenizer_save_path = os.path.join(cfg["output_dir"], "tokenizer")
    tokenizer.save_pretrained(tokenizer_save_path)
    print(f"💾 Saved extended tokenizer to: {tokenizer_save_path}\n")
    
    # ===== Load model =====
    print(f"{'='*60}")
    print(f"📥 Loading model: {cfg['model_id']}")
    print(f"{'='*60}\n")
    
    attn_impl = cfg.get("flash_attn_impl", "flash_attention_2")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        torch_dtype=torch.bfloat16 if cfg.get("bf16", True) else torch.float32,
        attn_implementation=attn_impl,
        token=hf_token,
        trust_remote_code=True,
    )
    
    original_embed_size = model.get_input_embeddings().weight.shape[0]
    
    # CRITICAL: Resize model embeddings to match extended tokenizer
    print(f"📐 Resizing model embeddings from {original_embed_size:,} to {len(tokenizer):,} tokens...")
    model.resize_token_embeddings(len(tokenizer))
    print(f"✅ Model embeddings resized to {model.get_input_embeddings().weight.shape[0]:,} tokens\n")
    
    # Tie weights after resizing
    try:
        model.tie_weights()
    except Exception:
        pass
    
    # Configure model
    model.config.pad_token_id = PAD_TOKEN_ID
    model.generation_config.eos_token_id = EOS_TOKEN_IDS
    model.generation_config.pad_token_id = PAD_TOKEN_ID
    model.config.use_cache = False  # Needed for gradient checkpointing
    
    # Enable gradient for new token embeddings
    print("🔓 Enabling gradient for input embeddings (for new tokens)...")
    model.get_input_embeddings().weight.requires_grad = True
    
    # ===== Optional: LoRA =====
    if cfg.get("lora", {}).get("enabled", False):
        from peft import LoraConfig, get_peft_model
        
        print(f"\n{'='*60}")
        print("🔧 Applying LoRA configuration...")
        print(f"{'='*60}\n")
        
        lcfg = LoraConfig(
            r=cfg["lora"]["r"],
            lora_alpha=cfg["lora"]["lora_alpha"],
            lora_dropout=cfg["lora"]["lora_dropout"],
            bias=cfg["lora"]["bias"],
            task_type=cfg["lora"]["task_type"],
            target_modules=cfg["lora"]["target_modules"],
        )
        model = get_peft_model(model, lcfg)
        print("✅ LoRA enabled\n")
    
    # ===== Dataset =====
    train_ds, eval_ds = prepare_dataset(cfg, tokenizer, hf_token)
    
    # ===== Data collator =====
    collator = OrpheusDataCollator(
        pad_token_id=PAD_TOKEN_ID,
        label_pad_token_id=LABEL_PAD_TOKEN_ID
    )
    
    # ===== Sample generation config =====
    sample_gen_cfg = None
    if cfg.get("eval_generation", {}).get("enabled", False):
        sg = cfg["eval_generation"]
        sample_gen_cfg = SampleGenConfig(
            every_n_evals=sg.get("every_n_evals", 1),
            num_samples=sg.get("num_samples", 3),
            max_new_tokens=sg.get("max_new_tokens", 4096),
            temperature=sg.get("temperature", 0.7),
            top_p=sg.get("top_p", 0.9),
            top_k=sg.get("top_k", 0),
            seed=sg.get("seed", 1234),
            decode_audio=sg.get("decode_audio", False),
            sample_rate=sg.get("sample_rate", 24000),
        )
    
    # Build callbacks
    callbacks = build_callbacks(
        tokenizer=tokenizer,
        eos_token_ids=EOS_TOKEN_IDS,
        sample_gen_cfg=sample_gen_cfg,
        sample_prompts=cfg.get("sample_prompts", [])
    )
    
    # ===== Training args =====
    args_tr = TrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg["num_epochs"],
        max_steps=cfg.get("max_steps", -1),
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        dataloader_num_workers=cfg.get("dataloader_num_workers", 4),
        dataloader_pin_memory=cfg.get("pin_memory", True),
        save_steps=cfg["save_steps"],
        save_total_limit=cfg.get("save_total_limit", 3),
        logging_steps=cfg["logging_steps"],
        eval_strategy=cfg.get("evaluation_strategy", "steps") if eval_ds else "no",
        eval_steps=cfg.get("eval_steps", 500) if eval_ds else None,
        learning_rate=cfg["learning_rate"],
        weight_decay=cfg.get("weight_decay", 0.01),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.05),
        gradient_checkpointing=cfg.get("gradient_checkpointing", True),
        bf16=cfg.get("bf16", True),
        report_to=["wandb"] if (wandb_cfg.get("enabled", True) and int(os.environ.get("RANK", "0")) == 0) else "none",
        optim=cfg.get("optim", "adamw_torch_fused"),
        remove_unused_columns=False,
        logging_first_step=True,
        save_safetensors=True,
        resume_from_checkpoint=cfg.get("resume_from_checkpoint"),
    )
    
    # ===== Trainer =====
    trainer = Trainer(
        model=model,
        args=args_tr,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        tokenizer=tokenizer,
        data_collator=collator,
        callbacks=callbacks,
    )
    
    # Print training info
    if wz.active or (int(os.environ.get("RANK", "0")) == 0):
        print("\n" + "="*60)
        print(f"🚀 Starting Elise Fine-tuning")
        print("="*60)
        print(f"📊 Train samples: {len(train_ds):,}")
        if eval_ds:
            print(f"📊 Eval samples: {len(eval_ds):,}")
        print(f"📊 Tokenizer vocab: {len(tokenizer):,}")
        print(f"📊 Model embeddings: {model.get_input_embeddings().weight.shape[0]:,}")
        print(f"📊 Batch size (per device): {cfg['per_device_train_batch_size']}")
        print(f"📊 Gradient accumulation: {cfg['gradient_accumulation_steps']}")
        print(f"📊 Effective batch size: {cfg['per_device_train_batch_size'] * cfg['gradient_accumulation_steps']}")
        print(f"📊 Learning rate: {cfg['learning_rate']}")
        print(f"📊 Epochs: {cfg['num_epochs']}")
        print(f"📊 Output dir: {cfg['output_dir']}")
        print("="*60 + "\n")
    
    # Train!
    trainer.train()
    
    # Save final checkpoint
    if wz.active or (int(os.environ.get("RANK", "0")) == 0):
        print("\n" + "="*60)
        print("💾 Saving final model and tokenizer...")
        trainer.save_model(cfg["output_dir"])
        print(f"✅ Saved to: {cfg['output_dir']}")
        print("="*60 + "\n")


if __name__ == "__main__":
    main()

