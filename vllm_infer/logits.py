"""
Logits processors for constraining vLLM generation.

`OnlyAudioAfterSOS` ensures that once the Start-of-Speech token is produced,
the model may only emit SNAC audio codes or the audio EOS token. This prevents
the classic "model keeps talking in text form" failure mode.
"""

from __future__ import annotations

from typing import List

import torch

from .constants import AUDIO_EOS_TOKEN_ID, SNAC_MAX_ID, SNAC_MIN_ID, SOS_TOKEN_ID


class OnlyAudioAfterSOS:
    def __init__(
        self,
        sos_id: int = SOS_TOKEN_ID,
        eos_id: int = AUDIO_EOS_TOKEN_ID,
        snac_min_id: int = SNAC_MIN_ID,
        snac_max_id: int = SNAC_MAX_ID,
        verbose: bool = False,
    ):
        self.sos_id = sos_id
        self.eos_id = eos_id
        self.snac_min_id = snac_min_id
        self.snac_max_id = snac_max_id
        self.verbose = verbose
        self._seen_sos = False

    def __call__(
        self,
        prompt_token_ids: List[int],
        generated_token_ids: List[int],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        if not self._seen_sos:
            all_ids = prompt_token_ids + generated_token_ids
            if self.sos_id in all_ids:
                self._seen_sos = True
                if self.verbose:
                    print("🎤 SOS detected: constraining logits to audio tokens")
            else:
                return logits

        mask = torch.full_like(logits, float("-inf"))
        mask[self.snac_min_id : self.snac_max_id + 1] = 0.0
        mask[self.eos_id] = 0.0
        return logits + mask

    def reset(self):
        self._seen_sos = False


class VLLMLogitsProcessor:
    """
    Adapter that matches the API vLLM expects for custom logits processors.
    """

    def __init__(self, processor: OnlyAudioAfterSOS):
        self.processor = processor

    def __call__(
        self,
        prompt_token_ids: List[int],
        generated_token_ids: List[int],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        return self.processor(prompt_token_ids, generated_token_ids, logits)

    def reset(self):
        self.processor.reset()


__all__ = ["OnlyAudioAfterSOS", "VLLMLogitsProcessor"]

