"""
Prompt builder that mirrors the 4-speaker SFT preprocessing format.

The dataset used prompts of the form:
    "Speaker: <emotion> text"

CRITICAL: Training uses "Aarvi:" NOT "<Aarvi>:" - must match exactly!

Before the model saw audio tokens we wrapped the prompt with:
    SOH, BOS, ... text ..., EOT, EOH, SOA, SOS

To make vLLM behave identically, we recreate the exact token sequence and then
decode it back to a string that can be fed to `engine.generate(...)`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from .constants import (
    BOS_TOKEN_ID,
    EOT_TOKEN_ID,
    EOH_TOKEN_ID,
    SOA_TOKEN_ID,
    SOH_TOKEN_ID,
    SOS_TOKEN_ID,
    SPEAKERS,
    EMOTION_TAGS,
)


def _token_list_to_text(tokenizer, token_ids: List[int]) -> str:
    """
    Decode IDs to a raw string without the cleanup that would remove special tokens.
    """
    return tokenizer.decode(
        token_ids,
        skip_special_tokens=False,
        clean_up_tokenization_spaces=False,
    )


@dataclass
class PromptBuilder:
    """
    Builds Orpheus-compatible prompts for vLLM.

    Args:
        tokenizer: HuggingFace tokenizer aligned with the fine-tuned model.
        allowed_speakers: List of speaker names (case-insensitive).
        allowed_emotions: List of emotion tags (expected to include angle brackets).
    """

    tokenizer: any  # transformers PreTrainedTokenizer
    allowed_speakers: Sequence[str] = SPEAKERS
    allowed_emotions: Sequence[str] = EMOTION_TAGS

    def __post_init__(self):
        self._speaker_map = {name.lower(): name for name in self.allowed_speakers}
        self._emotion_map = {
            tag.strip("<>"): tag for tag in self.allowed_emotions
        }

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def build_prompt(
        self,
        speaker: str,
        text: str,
        emotion: Optional[str] = None,
    ) -> str:
        """
        Build a textual prompt ready for vLLM.
        """
        _, prompt_text = self._build_prefix(speaker, text, emotion)
        return prompt_text

    def build_prefix_ids(
        self,
        speaker: str,
        text: str,
        emotion: Optional[str] = None,
    ) -> List[int]:
        """
        Build the underlying token IDs for debugging/inspection.
        """
        prefix_ids, _ = self._build_prefix(speaker, text, emotion)
        return prefix_ids

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _build_prefix(
        self,
        speaker: str,
        text: str,
        emotion: Optional[str],
    ) -> Tuple[List[int], str]:
        formatted_text = self._format_prompt_text(speaker, text, emotion)
        text_ids = self.tokenizer.encode(formatted_text, add_special_tokens=False)

        prefix_ids = (
            [SOH_TOKEN_ID, BOS_TOKEN_ID]
            + text_ids
            + [EOT_TOKEN_ID, EOH_TOKEN_ID, SOA_TOKEN_ID, SOS_TOKEN_ID]
        )
        prompt_text = _token_list_to_text(self.tokenizer, prefix_ids)
        return prefix_ids, prompt_text

    def _format_prompt_text(
        self,
        speaker: str,
        text: str,
        emotion: Optional[str],
    ) -> str:
        speaker_tag = self._normalize_speaker(speaker)
        emotion_tag = self._normalize_emotion(emotion)

        if emotion_tag:
            return f"{speaker_tag}: {emotion_tag} {text}"
        return f"{speaker_tag}: {text}"

    def _normalize_speaker(self, speaker: str) -> str:
        raw = speaker.strip().strip("<>").lower()
        if raw not in self._speaker_map:
            valid = ", ".join(self.allowed_speakers)
            raise ValueError(f"Unknown speaker '{speaker}'. Expected one of: {valid}")
        canonical = self._speaker_map[raw]
        # CRITICAL: Training uses "Aarvi:" NOT "<Aarvi>:" - must match exactly!
        return canonical

    def _normalize_emotion(self, emotion: Optional[str]) -> Optional[str]:
        if not emotion:
            return None

        stripped = emotion.strip()
        if stripped.startswith("<") and stripped.endswith(">"):
            stripped = stripped[1:-1]

        tag = self._emotion_map.get(stripped)
        if not tag:
            valid = ", ".join(self._emotion_map.keys())
            raise ValueError(f"Unknown emotion '{emotion}'. Expected one of: {valid}")
        return tag


__all__ = ["PromptBuilder"]

