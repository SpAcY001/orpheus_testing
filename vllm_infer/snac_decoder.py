"""
SNAC decoder utilities for Orpheus Hindi vLLM inference.

This is a direct adaptation of the Reference implementation with:
    - Async batching (optional)
    - Sliding-window mode (keeps middle 2048 samples for overlap-add streaming)
    - Warm-up trimming for first chunk in non-streaming mode
"""

from __future__ import annotations

import asyncio
from typing import List, Optional, Tuple

import numpy as np
import torch
from snac import SNAC

from .constants import (
    AUDIO_EOS_TOKEN_ID,
    SNAC_MODEL_ID,
    SNAC_OFFSET,
    SNAC_SAMPLE_RATE,
    SNAC_TOKENS_PER_FRAME,
)


class SNACDecoder:
    """
    Decode SNAC tokens (7-token frames) back to 24kHz waveforms.

    Any change here must stay in lockstep with the preprocessing code that
    packed the SNAC codes into 7-slot frames.
    """

    def __init__(
        self,
        device: str = "cuda",
        compile_decoder: bool = False,
        enable_batching: bool = False,
        max_batch_size: int = 64,
        batch_timeout_ms: int = 15,
    ):
        self.device = device
        self.enable_batching = enable_batching
        self.max_batch_size = max_batch_size
        self.batch_timeout_ms = batch_timeout_ms

        print(f"🎵 Loading SNAC 24kHz model to {device}...")
        self.snac_model = SNAC.from_pretrained(SNAC_MODEL_ID).eval().to(device)

        if compile_decoder:
            print("⚡ Compiling SNAC decoder with torch.compile...")
            self._compile_model()

        if enable_batching:
            self.request_queue = asyncio.Queue()
            self.batch_processor_task = None
            self._running = False
            print(
                f"📦 Batching enabled (max_batch={max_batch_size}, timeout={batch_timeout_ms}ms)"
            )

        print("✅ SNAC decoder initialized")

    def _compile_model(self):
        """Compile both the quantizer and decoder for faster throughput."""
        for frames in [4, 16, 32]:
            dummy_codes = [
                torch.randint(0, 4096, (1, frames), device=self.device),
                torch.randint(0, 4096, (1, frames * 2), device=self.device),
                torch.randint(0, 4096, (1, frames * 4), device=self.device),
            ]
            with torch.inference_mode():
                z_q = self.snac_model.quantizer.from_codes(dummy_codes)
                _ = self.snac_model.decoder(z_q)

        self.snac_model.decoder = torch.compile(
            self.snac_model.decoder, mode="max-autotune"
        )
        self.snac_model.quantizer = torch.compile(
            self.snac_model.quantizer, mode="reduce-overhead"
        )
        print("✅ SNAC decoder compiled")

    # ------------------------------------------------------------------
    # Core decode utilities
    # ------------------------------------------------------------------
    def unpack_snac_from_7(self, vocab_ids: List[int]) -> List[List[int]]:
        """
        Undo the 7-slot packing used during preprocessing.

        Frame layout (per slot):
            0: level-1
            1: level-2 even index
            2/3: level-3 first two entries
            4: level-2 odd index
            5/6: level-3 last two entries
        """
        if vocab_ids and vocab_ids[-1] == AUDIO_EOS_TOKEN_ID:
            vocab_ids = vocab_ids[:-1]

        frames = len(vocab_ids) // SNAC_TOKENS_PER_FRAME
        vocab_ids = vocab_ids[: frames * SNAC_TOKENS_PER_FRAME]

        if frames == 0:
            return [[], [], []]

        l1, l2, l3 = [], [], []
        for i in range(frames):
            slots = vocab_ids[i * 7 : (i + 1) * 7]
            l1.append((slots[0] - SNAC_OFFSET) % 4096)
            l2.extend(
                [
                    (slots[1] - SNAC_OFFSET) % 4096,
                    (slots[4] - SNAC_OFFSET) % 4096,
                ]
            )
            l3.extend(
                [
                    (slots[2] - SNAC_OFFSET) % 4096,
                    (slots[3] - SNAC_OFFSET) % 4096,
                    (slots[5] - SNAC_OFFSET) % 4096,
                    (slots[6] - SNAC_OFFSET) % 4096,
                ]
            )
        return [l1, l2, l3]

    @torch.inference_mode()
    def decode(
        self,
        snac_tokens: List[int],
        trim_warmup: bool = True,
        trim_amount: Optional[int] = None,
        use_sliding_window: bool = False,
    ) -> Optional[np.ndarray]:
        """
        Convert SNAC tokens → waveform.

        Args:
            snac_tokens: Tokens produced by the LLM (7 per frame).
            trim_warmup: Drop the first 2048 samples (decoder warm-up) in standard mode.
            trim_amount: Override for trim size (defaults to 2048).
            use_sliding_window: Keep only the middle 2048 samples (for overlap-add streaming).
        """
        if len(snac_tokens) < SNAC_TOKENS_PER_FRAME:
            print(
                f"⚠️  Not enough SNAC tokens: {len(snac_tokens)} < {SNAC_TOKENS_PER_FRAME}"
            )
            return None

        levels = self.unpack_snac_from_7(snac_tokens)
        if not levels[0]:
            return None

        codes = [
            torch.tensor(level, dtype=torch.long, device=self.device).unsqueeze(0)
            for level in levels
        ]

        z_q = self.snac_model.quantizer.from_codes(codes)
        audio = self.snac_model.decoder(z_q)[0, 0].cpu().numpy()

        if use_sliding_window:
            if len(audio) >= 4096:
                audio = audio[2048:4096]
        else:
            if trim_warmup:
                trim = 2048 if trim_amount is None else trim_amount
                if len(audio) > trim:
                    audio = audio[trim:]

        return audio

    def decode_to_bytes(
        self,
        snac_tokens: List[int],
        trim_warmup: bool = True,
        use_sliding_window: bool = False,
    ) -> Optional[bytes]:
        audio = self.decode(
            snac_tokens,
            trim_warmup=trim_warmup,
            use_sliding_window=use_sliding_window,
        )
        if audio is None:
            return None
        audio_int16 = (audio * 32767).astype(np.int16)
        return audio_int16.tobytes()

    def validate_tokens(self, snac_tokens: List[int]) -> bool:
        if len(snac_tokens) < SNAC_TOKENS_PER_FRAME:
            print(f"❌ Too few tokens: {len(snac_tokens)}")
            return False
        if len(snac_tokens) % SNAC_TOKENS_PER_FRAME != 0:
            print(
                f"⚠️  Warning: Token count {len(snac_tokens)} not divisible by 7."
                f" Truncating to {(len(snac_tokens) // 7) * 7}"
            )
        for idx, token_id in enumerate(snac_tokens):
            if token_id < SNAC_OFFSET or token_id > (SNAC_OFFSET + 4096 * SNAC_TOKENS_PER_FRAME - 1):
                print(f"❌ Invalid token at position {idx}: {token_id}")
                return False
        return True

    # ------------------------------------------------------------------
    # Async batching helpers
    # ------------------------------------------------------------------
    @property
    def is_running(self) -> bool:
        return self._running if self.enable_batching else False

    async def start_batch_processor(self):
        if not self.enable_batching or getattr(self, "_running", False):
            return
        self._running = True
        self.batch_processor_task = asyncio.create_task(self._batch_processor_loop())
        print("🚀 Batch processor started")

    async def stop_batch_processor(self):
        if not self.enable_batching or not getattr(self, "_running", False):
            return
        self._running = False
        if self.batch_processor_task:
            self.batch_processor_task.cancel()
            try:
                await self.batch_processor_task
            except asyncio.CancelledError:
                pass
        print("🛑 Batch processor stopped")

    async def decode_single_async(
        self,
        snac_tokens: List[int],
        trim_warmup: bool = True,
        use_sliding_window: bool = False,
    ) -> Optional[bytes]:
        if not self.enable_batching:
            return self.decode_to_bytes(
                snac_tokens, trim_warmup=trim_warmup, use_sliding_window=use_sliding_window
            )

        future = asyncio.Future()
        await self.request_queue.put((snac_tokens, trim_warmup, use_sliding_window, future))
        return await future

    async def _batch_processor_loop(self):
        while self._running:
            try:
                batch = await self._collect_batch()
                if batch:
                    await self._process_batch(batch)
            except asyncio.CancelledError:
                break
            except Exception as exc:
                print(f"❌ Batch processor error: {exc}")

    async def _collect_batch(self) -> List[Tuple[List[int], bool, bool, asyncio.Future]]:
        batch = []
        timeout = self.batch_timeout_ms / 1000.0
        try:
            first = await asyncio.wait_for(self.request_queue.get(), timeout=timeout)
            batch.append(first)
            while len(batch) < self.max_batch_size:
                try:
                    item = await asyncio.wait_for(self.request_queue.get(), timeout=timeout)
                    batch.append(item)
                except asyncio.TimeoutError:
                    break
        except asyncio.TimeoutError:
            pass
        return batch

    @torch.inference_mode()
    async def _process_batch(
        self,
        batch: List[Tuple[List[int], bool, bool, asyncio.Future]],
    ):
        if not batch:
            return

        token_seqs = [item[0] for item in batch]
        trim_flags = [item[1] for item in batch]
        sliding_flags = [item[2] for item in batch]
        futures = [item[3] for item in batch]

        lengths = {len(seq) for seq in token_seqs}
        same_length = len(lengths) == 1 and len(batch) > 1

        if same_length:
            try:
                audio_list = await self._decode_batch_same_length(
                    token_seqs, trim_flags, sliding_flags
                )
                for future, audio_bytes in zip(futures, audio_list):
                    if not future.done():
                        future.set_result(audio_bytes)
            except Exception as exc:
                for future in futures:
                    if not future.done():
                        future.set_exception(exc)
        else:
            for tokens, trim, sliding, future in batch:
                try:
                    audio_bytes = self.decode_to_bytes(
                        tokens, trim_warmup=trim, use_sliding_window=sliding
                    )
                    if not future.done():
                        future.set_result(audio_bytes)
                except Exception as exc:
                    if not future.done():
                        future.set_exception(exc)

    async def _decode_batch_same_length(
        self,
        token_sequences: List[List[int]],
        trim_warmup_flags: List[bool],
        sliding_window_flags: List[bool],
    ) -> List[Optional[bytes]]:
        if not token_sequences:
            return []

        unpacked = [self.unpack_snac_from_7(tokens) for tokens in token_sequences]
        valid_indices = [i for i, levels in enumerate(unpacked) if levels[0]]
        if not valid_indices:
            return [None] * len(token_sequences)

        codes = [
            torch.stack(
                [
                    torch.tensor(unpacked[i][level_idx], dtype=torch.long, device=self.device)
                    for i in valid_indices
                ],
                dim=0,
            )
            for level_idx in range(3)
        ]

        z_q = self.snac_model.quantizer.from_codes(codes)
        audio_batch = self.snac_model.decoder(z_q)

        audio_bytes: List[Optional[bytes]] = [None] * len(token_sequences)
        for batch_idx, orig_idx in enumerate(valid_indices):
            audio = audio_batch[batch_idx, 0].detach().cpu().numpy()
            if sliding_window_flags[orig_idx]:
                if len(audio) >= 4096:
                    audio = audio[2048:4096]
            elif trim_warmup_flags[orig_idx] and len(audio) > 2048:
                audio = audio[2048:]

            audio_int16 = (audio * 32767).astype(np.int16)
            audio_bytes[orig_idx] = audio_int16.tobytes()

        return audio_bytes


__all__ = ["SNACDecoder"]

