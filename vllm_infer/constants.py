"""
Shared constants for Orpheus Hindi vLLM inference.

These values mirror the successful `sft_training` pipeline so that our vLLM
stack stays in lock-step with training/tokenization assumptions.
"""

# ---------------------------------------------------------------------------
# Model + tokenizer defaults
# ---------------------------------------------------------------------------
# Updated to use emotion-trained model with 20 emotion special tokens
DEFAULT_HF_MODEL_ID = "redsky17/orpheus-hindi-4speakers-emotions"
DEFAULT_VLLM_DTYPE = "bfloat16"
DEFAULT_MAX_MODEL_LEN = 8192
DEFAULT_GPU_MEMORY_UTILIZATION = 0.9
DEFAULT_TENSOR_PARALLEL_SIZE = 1

# ---------------------------------------------------------------------------
# Special token IDs (mirrors preprocessing scripts)
# ---------------------------------------------------------------------------
BOS_TOKEN_ID = 128000
EOT_TOKEN_ID = 128009
SOH_TOKEN_ID = 128259
EOH_TOKEN_ID = 128260
SOA_TOKEN_ID = 128261
SOS_TOKEN_ID = 128257
EOS_TOKEN_ID = 128258
PAD_TOKEN_ID = 128263

# Audio-only stop token (used with vLLM stop sequences)
AUDIO_EOS_TOKEN_ID = EOS_TOKEN_ID

# ---------------------------------------------------------------------------
# SNAC codec
# ---------------------------------------------------------------------------
SNAC_OFFSET = 128266
SNAC_CODEBOOK_SIZE = 4096
SNAC_TOKENS_PER_FRAME = 7
SNAC_MIN_ID = SNAC_OFFSET
SNAC_MAX_ID = SNAC_OFFSET + (SNAC_CODEBOOK_SIZE * SNAC_TOKENS_PER_FRAME) - 1
SNAC_SAMPLE_RATE = 24000
SNAC_MODEL_ID = "hubertsiuzdak/snac_24khz"

# ---------------------------------------------------------------------------
# Generation defaults
# ---------------------------------------------------------------------------
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.9
DEFAULT_MAX_TOKENS = 4096
DEFAULT_MIN_TOKENS = 28
DEFAULT_REPETITION_PENALTY = 1.1

# Speakers / emotions supported by the fine-tune (handy for prompts + docs)
SPEAKERS = ("Aarvi", "Asha", "Bittu", "Mira")

# All 20 emotion special tokens trained in the model
# These are single tokens in the extended tokenizer (vocab 185,632)
EMOTION_TAGS = (
    # High frequency in dataset
    "<laugh>",           # laughs: 17,982
    "<sigh>",            # sighs: 11,060
    "<excited>",         # excited: 10,753
    "<giggle>",          # giggle/giggles: 8,183
    "<curious>",         # curious: 1,627
    "<scream>",          # screams: 1,143
    "<laugh_harder>",    # laughs harder: 1,023
    "<whisper>",         # whispers: 775
    "<sing>",            # sings: 261
    "<squeal>",          # squeals: 84
    "<angry>",           # angry: 64
    "<sarcastic>",       # sarcastic: 29
    # Additional useful emotions
    "<gasp>",            # gasps: 2
    "<chuckle>",         # common variant
    "<cry>",             # crying emotion
    "<warm>",            # warmly: 9
    "<confident>",       # confident: 6
    "<nervous>",         # nervous: 4
    "<surprised>",       # surprised: 2
    "<clear_throat>",    # clears throat: 3
)

__all__ = [
    "DEFAULT_HF_MODEL_ID",
    "DEFAULT_VLLM_DTYPE",
    "DEFAULT_MAX_MODEL_LEN",
    "DEFAULT_GPU_MEMORY_UTILIZATION",
    "DEFAULT_TENSOR_PARALLEL_SIZE",
    "BOS_TOKEN_ID",
    "EOT_TOKEN_ID",
    "SOH_TOKEN_ID",
    "EOH_TOKEN_ID",
    "SOA_TOKEN_ID",
    "SOS_TOKEN_ID",
    "EOS_TOKEN_ID",
    "PAD_TOKEN_ID",
    "AUDIO_EOS_TOKEN_ID",
    "SNAC_OFFSET",
    "SNAC_CODEBOOK_SIZE",
    "SNAC_TOKENS_PER_FRAME",
    "SNAC_MIN_ID",
    "SNAC_MAX_ID",
    "SNAC_SAMPLE_RATE",
    "SNAC_MODEL_ID",
    "DEFAULT_TEMPERATURE",
    "DEFAULT_TOP_P",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_MIN_TOKENS",
    "DEFAULT_REPETITION_PENALTY",
    "SPEAKERS",
    "EMOTION_TAGS",
]

