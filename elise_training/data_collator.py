"""
Data Collator for Orpheus TTS Training
Handles dynamic padding to batch maximum length
"""

import torch
from dataclasses import dataclass
from typing import Dict, List, Any


@dataclass
class OrpheusDataCollator:
    """
    Data collator for Orpheus TTS training.
    Dynamically pads sequences to the maximum length in each batch.
    """
    pad_token_id: int = 128263
    label_pad_token_id: int = -100
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Collate batch with dynamic padding.
        
        Args:
            features: List of dicts with 'input_ids' and optionally 'labels'
            
        Returns:
            Dict with padded 'input_ids', 'attention_mask', and 'labels'
        """
        # Extract input_ids
        input_ids = [f["input_ids"] for f in features]
        
        # Create attention mask (1 for real tokens, 0 for padding)
        if any("attention_mask" not in f for f in features):
            attention_mask = [[1] * len(ids) for ids in input_ids]
        else:
            attention_mask = [f["attention_mask"] for f in features]
        
        # Extract or create labels
        if any("labels" not in f for f in features):
            labels = input_ids  # If no labels, use input_ids
        else:
            labels = [f["labels"] for f in features]
        
        # Pad sequences to batch max length
        input_ids = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(i, dtype=torch.long) for i in input_ids],
            batch_first=True,
            padding_value=self.pad_token_id
        )
        
        attention_mask = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(m, dtype=torch.long) for m in attention_mask],
            batch_first=True,
            padding_value=0
        )
        
        labels = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(l, dtype=torch.long) for l in labels],
            batch_first=True,
            padding_value=self.label_pad_token_id
        )
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels
        }

