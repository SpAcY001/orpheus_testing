"""
Non-streaming inference pipeline for the Orpheus Hindi 4-speaker model.

This mirrors the behaviour of `sft_training/inference.py`, but runs on top of
the embedded vLLM engine for sub-second token generation.
"""

from __future__ import annotations

import io
import time
import wave
from dataclasses import dataclass
from typing import List, Optional

from .constants import (
    AUDIO_EOS_TOKEN_ID,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    SNAC_MIN_ID,
    SNAC_MAX_ID,
    SNAC_SAMPLE_RATE,
    SNAC_TOKENS_PER_FRAME,
    SOS_TOKEN_ID,
)
from .engine import VLLMEngine
from .prompt import PromptBuilder
from .snac_decoder import SNACDecoder


@dataclass
class GenerationResult:
    prompt: str
    generated_text: str
    token_ids: List[int]
    snac_tokens: List[int]
    pcm_audio: Optional[bytes]
    wav_audio: Optional[bytes]
    sample_rate: int
    generation_seconds: float


class OrpheusPipeline:
    """
    End-to-end non-streaming pipeline:
        prompt -> vLLM -> SNAC decode -> WAV bytes
    """

    def __init__(
        self,
        engine: VLLMEngine,
        prompt_builder: PromptBuilder,
        snac_decoder: SNACDecoder,
    ):
        self.engine = engine
        self.prompt_builder = prompt_builder
        self.snac_decoder = snac_decoder

    async def generate(
        self,
        speaker: str,
        text: str,
        emotion: Optional[str] = None,
        *,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        min_tokens: int = DEFAULT_MIN_TOKENS,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        seed: Optional[int] = None,
    ) -> Optional[GenerationResult]:
        prompt = self.prompt_builder.build_prompt(speaker, text, emotion)
        sampling_params = self.engine.build_sampling_params(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            min_tokens=min_tokens,
            repetition_penalty=repetition_penalty,
            stop_token_ids=[AUDIO_EOS_TOKEN_ID],
            seed=seed,
        )

        start = time.perf_counter()
        request_output = await self.engine.generate_full(prompt, sampling_params)
        if request_output is None:
            print("❌ vLLM returned no output")
            return None

        final_output = request_output.outputs[0]
        token_ids = final_output.token_ids
        snac_tokens = self._extract_snac_tokens(token_ids)

        if not snac_tokens:
            print("❌ No SNAC tokens found after SOS")
            return None

        if not self.snac_decoder.validate_tokens(snac_tokens):
            print("❌ SNAC validation failed")
            return None

        pcm_audio = self.snac_decoder.decode_to_bytes(snac_tokens, trim_warmup=True)
        if pcm_audio is None:
            print("❌ SNAC decode returned None")
            return None

        wav_audio = self._add_wav_header(pcm_audio, SNAC_SAMPLE_RATE)
        duration = time.perf_counter() - start

        return GenerationResult(
            prompt=prompt,
            generated_text=final_output.text,
            token_ids=token_ids,
            snac_tokens=snac_tokens,
            pcm_audio=pcm_audio,
            wav_audio=wav_audio,
            sample_rate=SNAC_SAMPLE_RATE,
            generation_seconds=duration,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _extract_snac_tokens(token_ids: List[int]) -> List[int]:
        post_sos = token_ids[:]
        try:
            eos_rel = post_sos.index(AUDIO_EOS_TOKEN_ID)
            post_sos = post_sos[:eos_rel]
        except ValueError:
            pass

        snac_tokens = [t for t in post_sos if SNAC_MIN_ID <= t <= SNAC_MAX_ID]
        complete = (len(snac_tokens) // SNAC_TOKENS_PER_FRAME) * SNAC_TOKENS_PER_FRAME
        return snac_tokens[:complete]

    @staticmethod
    def _add_wav_header(pcm_bytes: bytes, sample_rate: int) -> bytes:
        """Wrap raw PCM (int16 mono) in a WAV container."""
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # int16
            wf.setframerate(sample_rate)
            wf.writeframes(pcm_bytes)
        return buffer.getvalue()


__all__ = ["OrpheusPipeline", "GenerationResult"]

