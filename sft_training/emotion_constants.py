"""
4Speakers SFT Dataset Emotion Constants
Generated from dataset analysis - maps styles to emotion special tokens.

Dataset: bharathkumarK/4speakers_conversational (131,218 samples)
Styles: humorous, enthusiastic, casual, professional, friendly
Speakers: Aarvi, Asha, Bittu, Mira
Languages: hindi, hinglish, english

Discovered emotion tags in text (37 unique):
  - laughs: 17,982 occurrences
  - sighs: 11,060
  - excited: 10,753
  - giggle: 8,108
  - curious: 1,627
  - screams: 1,143
  - laughs harder: 1,023
  - whispers: 775
  - sings: 261
  - squeals: 84
  - giggles: 75
  - angry: 64
  - sarcastic: 29
  - and more...
"""

# Dataset styles and their emotion tag mappings
STYLE_TO_EMOTION = {
    'humorous': '<laugh>',
    'enthusiastic': '<excited>',
    'casual': '',  # neutral - no emotion tag
    'professional': '',  # neutral - no emotion tag
    'friendly': '',  # neutral - no emotion tag
}

# Speakers in the dataset (4 total)
SPEAKERS = ['Aarvi', 'Asha', 'Bittu', 'Mira']

# Emotion special tokens to add to tokenizer
# These will be added as additional_special_tokens so they tokenize as single tokens
# Based on discovered emotions in dataset text + common TTS emotions
EMOTION_TAGS = [
    # High frequency in dataset
    '<laugh>',           # laughs: 17,982
    '<sigh>',            # sighs: 11,060
    '<excited>',         # excited: 10,753
    '<giggle>',          # giggle/giggles: 8,183
    '<curious>',         # curious: 1,627
    '<scream>',          # screams: 1,143
    '<laugh_harder>',    # laughs harder: 1,023
    '<whisper>',         # whispers: 775
    '<sing>',            # sings: 261
    '<squeal>',          # squeals: 84
    '<angry>',           # angry: 64
    '<sarcastic>',       # sarcastic: 29
    # Additional useful emotions
    '<gasp>',            # gasps: 2
    '<chuckle>',         # common variant
    '<cry>',             # crying emotion
    '<warm>',            # warmly: 9
    '<confident>',       # confident: 6
    '<nervous>',         # nervous: 4
    '<surprised>',       # surprised: 2
    '<clear_throat>',    # clears throat: 3
]

# Text emotion to special token mapping
# Maps [emotion] tags found in text to our special tokens
TEXT_EMOTION_TO_TAG = {
    'laughs': '<laugh>',
    'laugh': '<laugh>',
    'laughing': '<laugh>',
    'sighs': '<sigh>',
    'sigh': '<sigh>',
    'sighing': '<sigh>',
    'excited': '<excited>',
    'giggle': '<giggle>',
    'giggles': '<giggle>',
    'giggling': '<giggle>',
    'curious': '<curious>',
    'screams': '<scream>',
    'scream': '<scream>',
    'screaming': '<scream>',
    'laughs harder': '<laugh_harder>',
    'whispers': '<whisper>',
    'whisper': '<whisper>',
    'whispering': '<whisper>',
    'sings': '<sing>',
    'sing': '<sing>',
    'singing': '<sing>',
    'squeals': '<squeal>',
    'squeal': '<squeal>',
    'angry': '<angry>',
    'sarcastic': '<sarcastic>',
    'gasps': '<gasp>',
    'gasp': '<gasp>',
    'gasping': '<gasp>',
    'chuckles': '<chuckle>',
    'chuckle': '<chuckle>',
    'chuckling': '<chuckle>',
    'cries': '<cry>',
    'cry': '<cry>',
    'crying': '<cry>',
    'warmly': '<warm>',
    'warm': '<warm>',
    'confident': '<confident>',
    'nervous': '<nervous>',
    'nervous laugh': '<nervous>',
    'surprised': '<surprised>',
    'clears throat': '<clear_throat>',
}

# Orpheus special token IDs (from base model)
PAD_TOKEN_ID = 128263  # Padding token
BOS_TOKEN_ID = 128000  # Begin of sequence
EOT_TOKEN_ID = 128009  # End of text turn
SOH_TOKEN_ID = 128259  # Start of Human
EOH_TOKEN_ID = 128260  # End of Human
SOA_TOKEN_ID = 128261  # Start of AI
SOS_TOKEN_ID = 128257  # Start of Speech
EOS_TOKEN_ID = 128258  # End of Speech (audio stop)
SNAC_OFFSET = 128266   # Start of SNAC codes

# SNAC configuration (7 codebooks, 4096 tokens each)
NUM_SNAC_CODEBOOKS = 7
SNAC_CODEBOOK_SIZE = 4096
NUM_SNAC_TOKENS = NUM_SNAC_CODEBOOKS * SNAC_CODEBOOK_SIZE  # 28,672 tokens

# Emotion tag count
NUM_EMOTION_TAGS = len(EMOTION_TAGS)

# Label masking
LABEL_PAD_TOKEN_ID = -100  # Masked positions in labels

# Audio config
SNAC_SAMPLE_RATE = 24000
MIN_AUDIO_DURATION = 0.5  # seconds
MAX_AUDIO_DURATION = 30.0  # seconds

# Total new tokens needed
TOTAL_NEW_TOKENS = NUM_SNAC_TOKENS + NUM_EMOTION_TAGS
