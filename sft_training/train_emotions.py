#!/usr/bin/env python3
"""
4Speakers SFT Training with Emotion Special Tokens

Based on the proven 4speakers training approach (tts_testing/finetune/train.py)
with added support for:
- Extended tokenizer with emotion special tokens
- Model embedding resize to match new vocab
"""

import argparse
import os
import sys
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

# Import callback from same directory
from callbacks_emotions import AudioGenerationCallback

# Get HF token from environment
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config_emotions.yaml")
    return parser.parse_args()


def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def collate_fn_builder(pad_token_id: int):
    """
    Data collator with attention mask - proven approach from 4speakers training.
    """
    def collate(features):
        input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
        
        # Pad sequences
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=pad_token_id
        )
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=-100
        )
        
        # Create attention_mask: 1 for real tokens, 0 for padding
        attention_mask = (input_ids != pad_token_id).long()
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }
    
    return collate


def main():
    args = parse_args()
    cfg = load_config(args.config)
    
    # Paths
    model_name = cfg["model_name_or_path"]
    tokenizer_path = cfg.get("tokenizer_path", cfg["dataset_path"] + "/tokenizer")
    dataset_path = cfg["dataset_path"]
    train_split = cfg.get("train_split", "train")
    eval_split = cfg.get("eval_split", "validation")
    
    print("=" * 80)
    print("4SPEAKERS SFT TRAINING WITH EMOTION SPECIAL TOKENS")
    print("=" * 80)
    print(f"Base model: {model_name}")
    print(f"Tokenizer: {tokenizer_path}")
    print(f"Dataset: {dataset_path}")
    print()
    
    # Load EXTENDED tokenizer (with emotion special tokens)
    print("Loading extended tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=cfg.get("trust_remote_code", True)
    )
    
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token_id = 128263  # Orpheus pad token
    
    print(f"Tokenizer vocab size: {len(tokenizer):,}")
    
    # Validate emotion tags are single tokens
    from emotion_constants import EMOTION_TAGS
    print(f"\nValidating {len(EMOTION_TAGS)} emotion tags...")
    for tag in EMOTION_TAGS[:5]:
        ids = tokenizer.encode(tag, add_special_tokens=False)
        status = "✓" if len(ids) == 1 else "✗"
        print(f"  {status} {tag}: {len(ids)} token(s)")
    print(f"  ... and {len(EMOTION_TAGS) - 5} more")
    
    # Load base model
    print(f"\nLoading base model: {model_name}")
    # Use bfloat16 for H100s - better numerical stability
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=cfg.get("trust_remote_code", True),
        torch_dtype=torch.bfloat16,
        token=HF_TOKEN,
    )
    
    original_vocab_size = model.config.vocab_size
    print(f"Original model vocab size: {original_vocab_size:,}")
    
    # CRITICAL: Resize model embeddings to match extended tokenizer
    if len(tokenizer) != original_vocab_size:
        print(f"\nResizing model embeddings: {original_vocab_size:,} -> {len(tokenizer):,}")
        model.resize_token_embeddings(len(tokenizer))
        print(f"New model vocab size: {model.config.vocab_size:,}")
    
    # Configure model
    model.config.pad_token_id = tokenizer.pad_token_id
    
    # Load dataset
    print(f"\nLoading dataset from: {dataset_path}")
    dataset = load_from_disk(dataset_path)
    train_dataset = dataset[train_split]
    eval_dataset = dataset[eval_split]
    
    print(f"Train samples: {len(train_dataset):,}")
    print(f"Eval samples: {len(eval_dataset):,}")
    
    # Data collator
    data_collator = collate_fn_builder(tokenizer.pad_token_id)
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=cfg["output_dir"],
        logging_dir=cfg.get("logging_dir", cfg["output_dir"]),
        num_train_epochs=cfg["num_train_epochs"],
        per_device_train_batch_size=cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=cfg["gradient_accumulation_steps"],
        learning_rate=float(cfg["learning_rate"]),
        warmup_steps=cfg.get("warmup_steps", 0),
        weight_decay=cfg.get("weight_decay", 0.0),
        fp16=cfg.get("fp16", False),
        bf16=cfg.get("bf16", False),
        gradient_checkpointing=cfg.get("gradient_checkpointing", False),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        logging_steps=cfg.get("logging_steps", 100),
        eval_steps=cfg.get("eval_steps"),
        save_steps=cfg.get("save_steps", 1000),
        save_total_limit=cfg.get("save_total_limit", 3),
        eval_strategy=cfg.get("eval_strategy", cfg.get("evaluation_strategy", "steps")),
        save_strategy=cfg.get("save_strategy", "steps"),
        load_best_model_at_end=cfg.get("load_best_model_at_end", False),
        metric_for_best_model=cfg.get("metric_for_best_model"),
        report_to=cfg.get("report_to", "none"),
        run_name=cfg.get("run_name"),
        dataloader_num_workers=cfg.get("dataloader_num_workers", 0),
        remove_unused_columns=False,
        ddp_find_unused_parameters=cfg.get("ddp_find_unused_parameters", False),
    )
    
    # Callbacks - audio generation during evaluation
    callbacks = [AudioGenerationCallback(tokenizer=tokenizer, model=model)]
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        callbacks=callbacks,
    )
    
    # Print training info
    print("\n" + "=" * 80)
    print("TRAINING CONFIGURATION")
    print("=" * 80)
    print(f"Output dir: {cfg['output_dir']}")
    print(f"Epochs: {cfg['num_train_epochs']}")
    print(f"Batch size (per device): {cfg['per_device_train_batch_size']}")
    print(f"Gradient accumulation: {cfg['gradient_accumulation_steps']}")
    print(f"Effective batch size: {cfg['per_device_train_batch_size'] * cfg['gradient_accumulation_steps'] * 8}")
    print(f"Learning rate: {cfg['learning_rate']}")
    print(f"Warmup steps: {cfg.get('warmup_steps', 0)}")
    print(f"FP16: {cfg.get('fp16', False)}")
    print(f"Gradient checkpointing: {cfg.get('gradient_checkpointing', False)}")
    print(f"W&B run: {cfg.get('run_name', 'N/A')}")
    print("=" * 80)
    print()
    
    # Start training
    print("Starting training...")
    trainer.train()
    
    # Save final model
    print("\nSaving final model...")
    trainer.save_model(cfg["output_dir"])
    tokenizer.save_pretrained(cfg["output_dir"])
    
    print("\n" + "=" * 80)
    print("TRAINING COMPLETE")
    print("=" * 80)
    print(f"Model saved to: {cfg['output_dir']}")


if __name__ == "__main__":
    main()

