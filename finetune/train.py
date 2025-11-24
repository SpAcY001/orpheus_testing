import argparse
import yaml
import os
import sys

import torch
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
CALLBACK_PATH = os.path.join(ROOT, "sft_training")
sys.path.append(CALLBACK_PATH)
from callbacks_with_audio import AudioGenerationCallback  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    return parser.parse_args()


def load_config(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def collate_fn_builder(pad_token_id: int):
    def collate(features):
        input_ids = [torch.tensor(f["input_ids"], dtype=torch.long) for f in features]
        labels = [torch.tensor(f["labels"], dtype=torch.long) for f in features]
        
        # Pad sequences
        input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=pad_token_id)
        labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)
        
        # Create attention_mask: 1 for real tokens, 0 for padding
        attention_mask = (input_ids != pad_token_id).long()
        
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return collate


def main():
    args = parse_args()
    cfg = load_config(args.config)

    model_name = cfg["model_name_or_path"]
    dataset_path = cfg["dataset_path"]
    train_split = cfg.get("train_split", "train")
    eval_split = cfg.get("eval_split", "validation")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=cfg.get("trust_remote_code", True))
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=cfg.get("trust_remote_code", True))
    model.config.pad_token_id = tokenizer.pad_token_id

    dataset = load_from_disk(dataset_path)
    train_dataset = dataset[train_split]
    eval_dataset = dataset[eval_split]

    data_collator = collate_fn_builder(tokenizer.pad_token_id)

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
        save_total_limit=cfg.get("save_total_limit", 2),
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

    callbacks = [AudioGenerationCallback(tokenizer=tokenizer, model=model)]

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        callbacks=callbacks,
    )

    trainer.train()


if __name__ == "__main__":
    main()

