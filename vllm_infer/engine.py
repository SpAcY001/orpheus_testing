"""
vLLM Engine Wrapper for Orpheus Hindi 4-speaker inference.

The wrapper keeps tokenizer + vLLM engine initialization in one place so that
the non-streaming and streaming pipelines can focus on prompt building and
SNAC decoding.
"""

from __future__ import annotations

import os
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncGenerator, Dict, Optional

from transformers import AutoTokenizer
from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams

from .constants import (
    DEFAULT_HF_MODEL_ID,
    DEFAULT_MAX_MODEL_LEN,
    DEFAULT_GPU_MEMORY_UTILIZATION,
    DEFAULT_TENSOR_PARALLEL_SIZE,
    DEFAULT_VLLM_DTYPE,
)


@dataclass
class EngineConfig:
    """
    Configuration for the embedded vLLM engine.

    Attributes:
        model_id: Hugging Face repo or local path containing the fine-tuned model.
        tokenizer_id: Explicit tokenizer path if different from model_id.
        dtype: Precision to run the model with (str accepted by vLLM).
        max_model_len: Maximum context length (should cover Orpheus prompt + audio).
        tensor_parallel_size: Number of GPUs for tensor parallelism.
        gpu_memory_utilization: Fraction of GPU memory vLLM may use.
        hf_token: Optional HF token for private repos (propagated to env var).
        download_dir: Optional cache directory for HF artifacts.
        engine_kwargs: Extra AsyncEngineArgs overrides (e.g. swap space, kv cache).
    """

    model_id: str = DEFAULT_HF_MODEL_ID
    tokenizer_id: Optional[str] = None
    dtype: str = DEFAULT_VLLM_DTYPE
    max_model_len: int = DEFAULT_MAX_MODEL_LEN
    tensor_parallel_size: int = DEFAULT_TENSOR_PARALLEL_SIZE
    gpu_memory_utilization: float = DEFAULT_GPU_MEMORY_UTILIZATION
    hf_token: Optional[str] = None
    download_dir: Optional[str] = None
    engine_kwargs: Dict[str, Any] = field(default_factory=dict)

    def to_engine_args(self) -> AsyncEngineArgs:
        """
        Build AsyncEngineArgs for vLLM consumption.

        vLLM requires the Hugging Face token to be set via the environment, so we
        populate HUGGING_FACE_HUB_TOKEN when hf_token is provided.
        """
        if self.hf_token:
            # vLLM reads this env var when pulling weights.
            os.environ.setdefault("HUGGING_FACE_HUB_TOKEN", self.hf_token)

        args = {
            "model": self.model_id,
            "tokenizer": self.tokenizer_id or self.model_id,
            "dtype": self.dtype,
            "max_model_len": self.max_model_len,
            "tensor_parallel_size": self.tensor_parallel_size,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "trust_remote_code": True,
            "download_dir": self.download_dir,
        }
        args.update(self.engine_kwargs)
        return AsyncEngineArgs(**args)


class VLLMEngine:
    """
    Thin wrapper around AsyncLLMEngine with tokenizer bootstrapping.

    Usage:
        config = EngineConfig(model_id="BayAreaBoys/orpheus-hindi-4speakers")
        engine = VLLMEngine(config)
        sampling = engine.build_sampling_params()
        async for output in engine.generate(prompt, sampling):
            ...
    """

    def __init__(self, config: EngineConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            config.tokenizer_id or config.model_id,
            trust_remote_code=True,
            token=config.hf_token,
        )
        if self.tokenizer.pad_token is None:
            # Ensure pad token exists to keep downstream masking simple.
            self.tokenizer.pad_token = self.tokenizer.eos_token

        engine_args = config.to_engine_args()
        self.engine = AsyncLLMEngine.from_engine_args(engine_args)

    @staticmethod
    def build_sampling_params(
        *,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 4096,
        min_tokens: int = 28,
        repetition_penalty: float = 1.1,
        stop_token_ids: Optional[list[int]] = None,
        seed: Optional[int] = None,
        **extra: Any,
    ) -> SamplingParams:
        """
        Convenience helper for constructing SamplingParams with Orpheus defaults.
        """
        params = {
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "min_tokens": min_tokens,
            "repetition_penalty": repetition_penalty,
            "stop_token_ids": stop_token_ids or [],
            "seed": seed,
        }
        params.update(extra)
        return SamplingParams(**params)

    async def generate(
        self,
        prompt: str,
        sampling_params: SamplingParams,
        request_id: Optional[str] = None,
    ) -> AsyncGenerator[Any, None]:
        """
        Stream results from vLLM. Consumers can iterate over the async generator to
        support both streaming and full generation flows.
        """
        req_id = request_id or self._make_request_id()
        results = self.engine.generate(
            prompt=prompt,
            sampling_params=sampling_params,
            request_id=req_id,
        )
        async for output in results:
            yield output

    async def generate_full(
        self,
        prompt: str,
        sampling_params: SamplingParams,
        request_id: Optional[str] = None,
    ) -> Any:
        """
        Convenience helper that collects the final response from the async stream.
        Returns the last RequestOutput object (matching HF transformers behaviour).
        """
        final_output = None
        async for output in self.generate(prompt, sampling_params, request_id):
            final_output = output
        return final_output

    @staticmethod
    def _make_request_id() -> str:
        return f"req-{uuid.uuid4().hex[:12]}"


__all__ = ["EngineConfig", "VLLMEngine"]

