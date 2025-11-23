"""
Inference script for fine-tuned Orpheus TTS model
Generates SNAC audio codes from text with emotion tags
"""

import os
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from snac import SNAC
import torchaudio
import soundfile as sf

# Orpheus Token IDs
SOH_TOKEN_ID = 128259
BOS_TOKEN_ID = 128000
EOT_TOKEN_ID = 128009
EOH_TOKEN_ID = 128260
SOA_TOKEN_ID = 128261
SOS_TOKEN_ID = 128257
EOS_TOKEN_ID = 128258
SNAC_OFFSET = 128266

# SNAC configuration
SNAC_NUM_LAYERS = 7
SNAC_CODEBOOK_SIZE = 4096
SNAC_SAMPLE_RATE = 24000


def decode_snac_codes_to_audio(snac_token_ids, snac_model, output_path="output.wav"):
    """
    Decode SNAC token IDs back to audio waveform.
    """
    def token_to_code(token_id, index):
        if token_id < SNAC_OFFSET:
            return None
        raw = token_id - SNAC_OFFSET
        code = raw - ((index % 7) * SNAC_CODEBOOK_SIZE)
        if code < 0 or code >= SNAC_CODEBOOK_SIZE:
            return None
        return code

    buffer = []
    for idx, token_id in enumerate(snac_token_ids):
        code = token_to_code(token_id, idx)
        if code is not None:
            buffer.append(code)

    if len(buffer) < 7:
        print("⚠️  Not enough SNAC tokens to decode audio")
        return None

    num_frames = len(buffer) // 7
    frame = buffer[: num_frames * 7]

    codes_0 = torch.tensor([], dtype=torch.long)
    codes_1 = torch.tensor([], dtype=torch.long)
    codes_2 = torch.tensor([], dtype=torch.long)

    for j in range(num_frames):
        i = 7 * j
        c0 = frame[i]
        c1_a, c1_b = frame[i + 1], frame[i + 4]
        c2_a, c2_b, c2_c, c2_d = frame[i + 2], frame[i + 3], frame[i + 5], frame[i + 6]

        codes_0 = torch.cat([codes_0, torch.tensor([c0], dtype=torch.long)])
        codes_1 = torch.cat([codes_1, torch.tensor([c1_a, c1_b], dtype=torch.long)])
        codes_2 = torch.cat([codes_2, torch.tensor([c2_a, c2_b, c2_c, c2_d], dtype=torch.long)])

    device = next(snac_model.parameters()).device
    codes_list = [
        codes_0.unsqueeze(0).to(device),
        codes_1.unsqueeze(0).to(device),
        codes_2.unsqueeze(0).to(device),
    ]

    with torch.no_grad():
        audio = snac_model.decode(codes_list)

    audio = audio.detach().cpu().squeeze().numpy()
    sf.write(output_path, audio, SNAC_SAMPLE_RATE)

    print(f"✅ Audio saved to: {output_path}")
    print(f"📊 Duration: {len(audio) / SNAC_SAMPLE_RATE:.2f} seconds")

    return audio


def generate_audio(
    text,
    model,
    tokenizer,
    snac_model=None,
    max_new_tokens=1024,
    temperature=0.7,
    top_p=0.9,
    output_path="generated_audio.wav"
):
    """
    Generate audio from text using fine-tuned Orpheus model.
    
    Args:
        text: Input text with emotion tags (e.g., "<laugh> Hello!")
        model: Fine-tuned Orpheus model
        tokenizer: Tokenizer with emotion tags
        snac_model: SNAC model for decoding (optional)
        max_new_tokens: Max tokens to generate
        temperature: Sampling temperature
        top_p: Nucleus sampling
        output_path: Where to save audio
    """
    device = next(model.parameters()).device
    
    print(f"\n{'='*60}")
    print(f"🎵 Generating Audio from Text")
    print(f"{'='*60}")
    print(f"📝 Input: {text}")
    print(f"🌡️  Temperature: {temperature}, Top-p: {top_p}")
    print(f"{'='*60}\n")
    
    # Tokenize text
    text_tokens = tokenizer.encode(text, add_special_tokens=False)
    
    # Build Orpheus sequence prefix
    # SOH + BOS + text + EOT + EOH + SOA + SOS
    input_ids = [
        SOH_TOKEN_ID,
        BOS_TOKEN_ID
    ] + text_tokens + [
        EOT_TOKEN_ID,
        EOH_TOKEN_ID,
        SOA_TOKEN_ID,
        SOS_TOKEN_ID
    ]
    
    input_tensor = torch.tensor([input_ids], dtype=torch.long).to(device)
    
    print(f"📊 Input sequence length: {len(input_ids)} tokens")
    print(f"📊 Generating up to {max_new_tokens} new tokens...")
    
    # Generate
    model.eval()
    with torch.no_grad():
        outputs = model.generate(
            input_tensor,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            eos_token_id=EOS_TOKEN_ID,
            pad_token_id=tokenizer.pad_token_id or EOS_TOKEN_ID,
        )
    
    generated_ids = outputs[0].tolist()
    
    print(f"✅ Generation complete!")
    print(f"📊 Total sequence length: {len(generated_ids)} tokens")
    print(f"📊 Generated tokens: {len(generated_ids) - len(input_ids)}")
    
    # Extract SNAC codes (tokens after SOS, before EOS)
    try:
        sos_idx = generated_ids.index(SOS_TOKEN_ID)
        try:
            eos_idx = generated_ids.index(EOS_TOKEN_ID, sos_idx + 1)
            snac_token_ids = generated_ids[sos_idx + 1:eos_idx]
        except ValueError:
            # EOS not found, take everything after SOS
            snac_token_ids = generated_ids[sos_idx + 1:]
    except ValueError:
        print("⚠️  SOS token not found in generation")
        snac_token_ids = []
    
    print(f"📊 SNAC tokens extracted: {len(snac_token_ids)}")
    print(f"📊 Expected frames: {len(snac_token_ids) // SNAC_NUM_LAYERS}")
    
    # Show first few generated tokens for debugging
    print(f"\n🔍 First 20 generated tokens: {generated_ids[len(input_ids):len(input_ids)+20]}")
    
    # Decode full sequence
    decoded_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
    print(f"\n📝 Full decoded sequence (first 500 chars):\n{decoded_text[:500]}")
    
    # Decode SNAC to audio if model available
    if snac_model and len(snac_token_ids) > 0:
        print(f"\n{'='*60}")
        print(f"🎵 Decoding SNAC codes to audio...")
        print(f"{'='*60}\n")
        audio = decode_snac_codes_to_audio(snac_token_ids, snac_model, output_path)
        
        if audio is not None:
            return audio, snac_token_ids
    else:
        if not snac_model:
            print("\n⚠️  SNAC model not loaded - cannot decode to audio")
            print("💡 SNAC codes were generated successfully!")
        print(f"💾 SNAC token IDs: {snac_token_ids[:50]}{'...' if len(snac_token_ids) > 50 else ''}")
    
    return None, snac_token_ids


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Generate audio from text using fine-tuned Orpheus")
    parser.add_argument("--model_path", type=str, default="checkpoints_elise_preprocessed",
                      help="Path to fine-tuned model")
    parser.add_argument("--text", type=str, required=True,
                      help="Text to generate audio from (can include emotion tags)")
    parser.add_argument("--output", type=str, default="generated_audio.wav",
                      help="Output audio file path")
    parser.add_argument("--max_tokens", type=int, default=1024,
                      help="Maximum new tokens to generate")
    parser.add_argument("--temperature", type=float, default=0.7,
                      help="Sampling temperature")
    parser.add_argument("--top_p", type=float, default=0.9,
                      help="Nucleus sampling top-p")
    parser.add_argument("--no_snac_decode", action="store_true",
                      help="Skip SNAC decoding (just generate codes)")
    
    args = parser.parse_args()
    
    print(f"\n{'='*60}")
    print(f"🚀 Orpheus TTS Inference")
    print(f"{'='*60}\n")
    
    # Load tokenizer
    print(f"📥 Loading tokenizer from: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    print(f"✅ Tokenizer loaded: {len(tokenizer):,} tokens\n")
    
    # Load model
    print(f"📥 Loading fine-tuned model from: {args.model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print(f"✅ Model loaded on device: {next(model.parameters()).device}\n")
    
    # Load SNAC model for decoding
    snac_model = None
    if not args.no_snac_decode:
        try:
            print(f"📥 Loading SNAC model for audio decoding...")
            snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz")
            snac_model.eval()
            device = next(model.parameters()).device
            snac_model = snac_model.to(device)
            print(f"✅ SNAC model loaded\n")
        except Exception as e:
            print(f"⚠️  Could not load SNAC model: {e}")
            print(f"   Will generate SNAC codes only (no audio output)\n")
    
    # Generate
    audio, snac_codes = generate_audio(
        text=args.text,
        model=model,
        tokenizer=tokenizer,
        snac_model=snac_model,
        max_new_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        output_path=args.output
    )
    
    print(f"\n{'='*60}")
    print(f"✅ Inference Complete!")
    print(f"{'='*60}\n")
    
    if audio is not None:
        print(f"🎵 Audio saved to: {args.output}")
        print(f"🔊 You can play it with: aplay {args.output}")
    else:
        print(f"💾 SNAC codes generated: {len(snac_codes)} tokens")
        print(f"💡 Use --no_snac_decode to skip audio decoding")
    
    print()


if __name__ == "__main__":
    main()

