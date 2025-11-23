"""
Training script for preprocessed Orpheus TTS dataset
Works with datasets that already have input_ids and labels with SNAC codes
"""

import os
import yaml
import torch
from datasets import load_from_disk
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    Trainer,
    TrainingArguments,
)

from data_collator import OrpheusDataCollator
from callbacks import RankZeroWandBInit, build_callbacks, SampleGenConfig


def set_hopper_fastpath(tf32=True):
    """Enable TF32 for H200 GPU optimization"""
    torch.backends.cuda.matmul.allow_tf32 = bool(tf32)
    torch.backends.cudnn.allow_tf32 = bool(tf32)
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass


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
    
    # ===== Load tokenizer from preprocessed dataset =====
    print(f"\n{'='*60}")
    print(f"📥 Loading tokenizer from: {cfg['tokenizer_path']}")
    print(f"{'='*60}\n")
    
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["tokenizer_path"],
        trust_remote_code=True,
        local_files_only=True
    )
    
    print(f"✅ Tokenizer loaded: {len(tokenizer):,} tokens\n")
    
    # ===== Load model =====
    print(f"{'='*60}")
    print(f"📥 Loading model: {cfg['model_id']}")
    print(f"{'='*60}\n")
    
    attn_impl = cfg.get("flash_attn_impl", "eager")
    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        torch_dtype=torch.bfloat16 if cfg.get("bf16", True) else torch.float32,
        attn_implementation=attn_impl,
        token=hf_token,
        trust_remote_code=True,
    )
    
    original_embed_size = model.get_input_embeddings().weight.shape[0]
    
    # Resize model embeddings to match tokenizer
    if len(tokenizer) != original_embed_size:
        print(f"📐 Resizing model embeddings from {original_embed_size:,} to {len(tokenizer):,} tokens...")
        model.resize_token_embeddings(len(tokenizer))
        print(f"✅ Model embeddings resized to {model.get_input_embeddings().weight.shape[0]:,} tokens\n")
    else:
        print(f"✅ Model embeddings already match tokenizer: {original_embed_size:,} tokens\n")
    
    # Tie weights after resizing
    try:
        model.tie_weights()
    except Exception:
        pass
    
    # Configure model
    model.config.pad_token_id = cfg["pad_token_id"]
    model.generation_config.eos_token_id = cfg["eos_token_ids"]
    model.generation_config.pad_token_id = cfg["pad_token_id"]
    model.config.use_cache = False  # Needed for gradient checkpointing
    
    # Enable gradient for embeddings (important for new tokens)
    print("🔓 Enabling gradient for input embeddings...")
    model.get_input_embeddings().weight.requires_grad = True
    
    # ===== Load preprocessed dataset =====
    print(f"\n{'='*60}")
    print(f"📥 Loading preprocessed dataset: {cfg['dataset_path']}")
    print(f"{'='*60}\n")
    
    dataset = load_from_disk(cfg["dataset_path"])
    print(f"✅ Loaded {len(dataset):,} samples")
    print(f"📊 Columns: {dataset.column_names}\n")
    
    # Create eval split if needed
    if cfg.get("eval_holdout_pct", 0) > 0:
        split = dataset.train_test_split(
            test_size=cfg["eval_holdout_pct"],
            seed=cfg.get("shuffle_seed", 42)
        )
        train_ds, eval_ds = split["train"], split["test"]
        print(f"📊 Train samples: {len(train_ds):,}")
        print(f"📊 Eval samples: {len(eval_ds):,}\n")
    else:
        train_ds = dataset
        eval_ds = None
        print(f"📊 No evaluation split created\n")
    
    # Remove columns we don't need for training
    keep_cols = ['input_ids', 'labels']
    remove_cols = [col for col in train_ds.column_names if col not in keep_cols]
    if remove_cols:
        train_ds = train_ds.remove_columns(remove_cols)
        if eval_ds:
            eval_ds = eval_ds.remove_columns(remove_cols)
        print(f"📊 Removed columns: {remove_cols}")
        print(f"📊 Keeping: {train_ds.column_names}\n")
    
    # ===== Data collator =====
    collator = OrpheusDataCollator(
        pad_token_id=cfg["pad_token_id"],
        label_pad_token_id=cfg["label_pad_token_id"]
    )
    
    # ===== Sample generation config =====
    sample_gen_cfg = None
    if cfg.get("eval_generation", {}).get("enabled", False):
        sg = cfg["eval_generation"]
        sample_gen_cfg = SampleGenConfig(
            every_n_evals=sg.get("every_n_evals", 1),
            num_samples=sg.get("num_samples", 3),
            max_new_tokens=sg.get("max_new_tokens", 1024),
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
        eos_token_ids=cfg["eos_token_ids"],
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
        eval_steps=cfg.get("eval_steps", 50) if eval_ds else None,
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
        print(f"🚀 Starting Elise Training (Preprocessed Dataset)")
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

