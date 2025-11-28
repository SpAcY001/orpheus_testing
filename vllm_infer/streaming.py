"""
Sliding-window (streaming) inference pipeline.

Every 7 SNAC tokens (one frame) we decode the last 28 tokens, keep the middle
2048 samples, and yield them to the caller. This matches the Canopy Labs
reference implementation and avoids audible pops when concatenating chunks.
"""

from __future__ import annotations

import time
import uuid
from typing import AsyncGenerator, List, Optional

from .constants import (
    AUDIO_EOS_TOKEN_ID,
    DEFAULT_MAX_TOKENS,
    DEFAULT_MIN_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    SNAC_MIN_ID,
    SNAC_MAX_ID,
    SNAC_TOKENS_PER_FRAME,
)
from .engine import VLLMEngine
from .prompt import PromptBuilder
from .snac_decoder import SNACDecoder


class StreamingPipeline:
    def __init__(
        self,
        engine: VLLMEngine,
        prompt_builder: PromptBuilder,
        snac_decoder: SNACDecoder,
    ):
        self.engine = engine
        self.prompt_builder = prompt_builder
        self.snac_decoder = snac_decoder

    async def stream_audio(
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
    ) -> AsyncGenerator[bytes, None]:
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

        request_id = f"stream-{uuid.uuid4().hex[:10]}"
        token_buffer: List[int] = []
        total_tokens = 0
        start_time = time.perf_counter()

        async for request_output in self.engine.generate(
            prompt, sampling_params, request_id=request_id
        ):
            generated = request_output.outputs[0].token_ids
            new_tokens = generated[total_tokens:]
            total_tokens = len(generated)

            for token in new_tokens:
                if SNAC_MIN_ID <= token <= SNAC_MAX_ID:
                    token_buffer.append(token)
                    if (
                        len(token_buffer) >= SNAC_TOKENS_PER_FRAME * 4
                        and len(token_buffer) % SNAC_TOKENS_PER_FRAME == 0
                    ):
                        window = token_buffer[-SNAC_TOKENS_PER_FRAME * 4 :]
                        audio_bytes = await self._decode_window(window)
                        if audio_bytes:
                            yield audio_bytes

        elapsed = time.perf_counter() - start_time
        print(
            f"✅ Streaming complete "
            f"({total_tokens} tokens, {(elapsed):.2f}s total)"
        )

    async def _decode_window(self, window_tokens: List[int]) -> Optional[bytes]:
        """
        Decode the last 28 tokens (4 frames) and return the middle 2048 samples.
        """
        return await self.snac_decoder.decode_single_async(
            window_tokens,
            trim_warmup=False,
            use_sliding_window=True,
        )


__all__ = ["StreamingPipeline"]

