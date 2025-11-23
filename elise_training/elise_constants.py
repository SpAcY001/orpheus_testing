"""
Elise Dataset Constants
Contains all 46 emotion tags from MrDragonFox/Elise dataset
"""

# All emotion tags from Elise dataset (46 total)
# Sorted alphabetically for consistency
ALL_ELISE_EMOTION_TAGS = [
    "<Chuckle>",
    "<Chuckles>",
    "<Finger cracks>",
    "<breathes deeply>",
    "<bruit de bouche>",  # French: mouth noise
    "<burps>",
    "<chewing>",
    "<chuckles>",
    "<clears throat>",
    "<clicks tongue>",
    "<coughs>",
    "<exhales>",
    "<fabric rustling>",
    "<gasps>",
    "<giggles>",
    "<habla en inglés>",  # Spanish: speaks in English
    "<hugging sound>",
    "<kissing noise>",
    "<kissing noises>",
    "<laughs>",
    "<laughs nervously>",
    "<long pause>",
    "<moans>",
    "<mouchoir éternue>",  # French: handkerchief sneeze
    "<mouth sounds>",
    "<music>",
    "<nervous laughter>",
    "<normal volume>",
    "<romantic music playing>",
    "<sadly>",
    "<scoffs>",
    "<sensual music>",
    "<sigh>",
    "<sighing>",
    "<sighs>",
    "<singing>",
    "<smacks lips>",
    "<smooches>",
    "<sniffs>",
    "<sonora>",  # Spanish
    "<stutters>",
    "<tapping sounds>",
    "<trails off>",
    "<whispers>",
    "<yawning>",
    "<천잰소리>",  # Korean: chattering sound
]

# Orpheus special tokens (matching reference config)
# These are standard Orpheus tokens that should already exist in the base tokenizer
PAD_TOKEN_ID = 128263  # <custom_token_7> - NEVER alias to EOS
EOS_TOKEN_IDS = [128009, 128258]  # [EOT, EOS] - text end and audio end
LABEL_PAD_TOKEN_ID = -100  # Masked positions in labels

# SNAC configuration (7 codebooks, 4096 tokens each)
NUM_SNAC_CODEBOOKS = 7
SNAC_CODEBOOK_SIZE = 4096
NUM_SNAC_TOKENS = NUM_SNAC_CODEBOOKS * SNAC_CODEBOOK_SIZE  # 28,672 tokens

# Total new tokens needed: SNAC tokens + emotion tags
NUM_EMOTION_TAGS = len(ALL_ELISE_EMOTION_TAGS)  # 46
TOTAL_NEW_TOKENS = NUM_SNAC_TOKENS + NUM_EMOTION_TAGS  # 28,718

print(f"✅ Loaded {NUM_EMOTION_TAGS} Elise emotion tags")
print(f"📊 Total new tokens needed: {TOTAL_NEW_TOKENS} (SNAC: {NUM_SNAC_TOKENS} + Emotions: {NUM_EMOTION_TAGS})")

