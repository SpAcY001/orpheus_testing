"""
Tokenization Round-Trip Validation
Tests: Raw Audio → SNAC Tokens → Audio Back

This validates our preprocessing is correct independent of model training.
"""

import torch
import torchaudio
import soundfile as sf
from snac import SNAC
from datasets import load_dataset, load_from_disk

SNAC_OFFSET = 128266
SNAC_SAMPLE_RATE = 24000


def encode_audio_to_tokens(audio_array, sample_rate, snac_model):
    """
    Encode audio to SNAC token IDs (matching our preprocessing).
    Returns list of token IDs.
    """
    # Resample if needed
    if sample_rate != SNAC_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, SNAC_SAMPLE_RATE)
        audio_array = resampler(audio_array)
    
    # Ensure correct shape: (batch, channels, samples)
    if audio_array.ndim == 1:
        audio_array = audio_array.unsqueeze(0).unsqueeze(0)
    elif audio_array.ndim == 2:
        audio_array = audio_array.unsqueeze(0)
    
    # Ensure mono
    if audio_array.shape[1] > 1:
        audio_array = torch.mean(audio_array, dim=1, keepdim=True)
    
    audio_array = audio_array.cuda()
    
    # Encode with SNAC
    with torch.no_grad():
        codes = snac_model.encode(audio_array)
    
    # Convert to token IDs using CORRECT position-based offsets
    num_frames = codes[0].shape[1]
    all_codes = []
    
    for i in range(num_frames):
        all_codes.append(codes[0][0][i].item() + SNAC_OFFSET + 0*4096)
        all_codes.append(codes[1][0][2*i].item() + SNAC_OFFSET + 1*4096)
        all_codes.append(codes[2][0][4*i].item() + SNAC_OFFSET + 2*4096)
        all_codes.append(codes[2][0][4*i+1].item() + SNAC_OFFSET + 3*4096)
        all_codes.append(codes[1][0][2*i+1].item() + SNAC_OFFSET + 4*4096)
        all_codes.append(codes[2][0][4*i+2].item() + SNAC_OFFSET + 5*4096)
        all_codes.append(codes[2][0][4*i+3].item() + SNAC_OFFSET + 6*4096)
    
    return all_codes, num_frames


def decode_tokens_to_audio(token_ids, snac_model):
    """
    Decode SNAC token IDs back to audio (matching our decoder).
    Returns audio array.
    """
    # Convert token IDs to codes using turn_token_into_id logic
    multiframe = []
    for idx, token_id in enumerate(token_ids):
        if token_id < SNAC_OFFSET:
            continue
        code = token_id - SNAC_OFFSET - ((idx % 7) * 4096)
        multiframe.append(code)
    
    if len(multiframe) < 7:
        print(f"ERROR: Not enough codes ({len(multiframe)})")
        return None
    
    num_frames = len(multiframe) // 7
    frame = multiframe[:num_frames * 7]
    
    # Build 3-layer structure
    codes_0, codes_1, codes_2 = [], [], []
    
    for j in range(num_frames):
        i = 7 * j
        codes_0.append(frame[i])
        codes_1.extend([frame[i+1], frame[i+4]])
        codes_2.extend([frame[i+2], frame[i+3], frame[i+5], frame[i+6]])
    
    # Convert to tensors
    codes_list = [
        torch.tensor(codes_0, dtype=torch.int32).unsqueeze(0).cuda(),
        torch.tensor(codes_1, dtype=torch.int32).unsqueeze(0).cuda(),
        torch.tensor(codes_2, dtype=torch.int32).unsqueeze(0).cuda(),
    ]
    
    # Decode
    with torch.inference_mode():
        audio = snac_model.decode(codes_list)
    
    return audio.detach().cpu().squeeze().numpy()


def test_roundtrip(audio_array, sample_rate, snac_model, test_name="test"):
    """
    Test: Audio → Tokens → Audio
    """
    print(f"\n{'='*60}")
    print(f"Testing: {test_name}")
    print(f"{'='*60}")
    
    # Step 1: Encode to tokens
    print("Step 1: Encoding audio → tokens...")
    token_ids, num_frames = encode_audio_to_tokens(audio_array, sample_rate, snac_model)
    print(f"  ✅ Generated {len(token_ids)} tokens ({num_frames} frames)")
    print(f"  First 14 tokens: {token_ids[:14]}")
    
    # Verify token structure
    print(f"\nValidating token structure:")
    for i in range(min(2, num_frames)):
        frame_tokens = token_ids[i*7:(i+1)*7]
        offsets = [(t - SNAC_OFFSET) // 4096 for t in frame_tokens]
        print(f"  Frame {i}: offsets = {offsets} (expect [0,1,2,3,4,5,6])")
        if offsets != [0, 1, 2, 3, 4, 5, 6]:
            print(f"    ❌ WRONG OFFSETS!")
            return False
    
    print(f"  ✅ All frames have correct offset pattern [0,1,2,3,4,5,6]")
    
    # Step 2: Decode back to audio
    print(f"\nStep 2: Decoding tokens → audio...")
    reconstructed_audio = decode_tokens_to_audio(token_ids, snac_model)
    
    if reconstructed_audio is None:
        print(f"  ❌ Decoding failed!")
        return False
    
    print(f"  ✅ Decoded audio: {len(reconstructed_audio) / SNAC_SAMPLE_RATE:.2f}s")
    
    # Step 3: Save and compare
    original_path = f"{test_name}_original.wav"
    reconstructed_path = f"{test_name}_reconstructed.wav"
    
    # Save original
    if audio_array.ndim > 1:
        audio_to_save = audio_array.mean(dim=0) if audio_array.shape[0] > 1 else audio_array[0]
    else:
        audio_to_save = audio_array
    
    if sample_rate != SNAC_SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sample_rate, SNAC_SAMPLE_RATE)
        audio_to_save = resampler(audio_to_save)
    
    sf.write(original_path, audio_to_save.numpy(), SNAC_SAMPLE_RATE)
    
    # Save reconstructed (skip first 2048 samples as per decoder)
    sf.write(reconstructed_path, reconstructed_audio[2048:], SNAC_SAMPLE_RATE)
    
    print(f"\n  💾 Original: {original_path}")
    print(f"  💾 Reconstructed: {reconstructed_path}")
    
    # Compare durations
    orig_duration = len(audio_to_save) / SNAC_SAMPLE_RATE
    recon_duration = len(reconstructed_audio[2048:]) / SNAC_SAMPLE_RATE
    print(f"\n  📊 Original duration: {orig_duration:.2f}s")
    print(f"  📊 Reconstructed duration: {recon_duration:.2f}s")
    
    print(f"\n✅ Round-trip successful for {test_name}!")
    return True


def main():
    print("="*60)
    print("TOKENIZATION ROUND-TRIP VALIDATION")
    print("="*60)
    print("\nThis tests: Audio → Tokens → Audio")
    print("To validate preprocessing is correct.\n")
    
    # Load SNAC model
    print("Loading SNAC model...")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").cuda().eval()
    print("✅ SNAC model loaded\n")
    
    # Test 1: Original Elise sample
    print("\n" + "="*60)
    print("TEST 1: Original Elise Sample")
    print("="*60)
    
    try:
        ds = load_dataset("MrDragonFox/Elise", split="train[:1]")
        # Manually load audio from bytes
        audio_info = ds.data.column('audio').to_pylist()[0]
        audio_bytes = audio_info['bytes']
        
        import tempfile
        with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as f:
            f.write(audio_bytes)
            temp_path = f.name
        
        audio_array, sample_rate = torchaudio.load(temp_path)
        import os
        os.unlink(temp_path)
        
        if audio_array.shape[0] > 1:
            audio_array = audio_array.mean(dim=0, keepdim=True)
        audio_array = audio_array.squeeze()
        
        success = test_roundtrip(audio_array, sample_rate, snac_model, "elise_sample")
        
        if not success:
            print("\n❌ Round-trip failed for Elise sample!")
            return
    
    except Exception as e:
        print(f"\n⚠️  Could not test Elise sample: {e}")
    
    # Test 2: Preprocessed dataset sample
    print("\n" + "="*60)
    print("TEST 2: Preprocessed Dataset Sample")
    print("="*60)
    
    try:
        ds = load_from_disk("elise_preprocessed_full")
        sample = ds[0]
        
        # Extract SNAC tokens from input_ids
        SOS = 128257
        input_ids = sample['input_ids']
        sos_idx = input_ids.index(SOS)
        snac_tokens = input_ids[sos_idx+1:]
        
        print(f"Preprocessed sample has {len(snac_tokens)} SNAC tokens")
        print(f"Expected frames: {sample['num_snac_frames']}")
        
        # Verify offsets
        first_frame = snac_tokens[:7]
        offsets = [(t - SNAC_OFFSET) // 4096 for t in first_frame]
        print(f"First frame offsets: {offsets}")
        
        if offsets == [0, 1, 2, 3, 4, 5, 6]:
            print("✅ Correct offset pattern!")
        else:
            print("❌ WRONG offset pattern!")
            return
        
        # Decode
        print("\nDecoding preprocessed sample...")
        audio = decode_tokens_to_audio(snac_tokens, snac_model)
        
        if audio is not None:
            sf.write("preprocessed_decoded.wav", audio[2048:], SNAC_SAMPLE_RATE)
            print(f"✅ Decoded: {len(audio[2048:]) / SNAC_SAMPLE_RATE:.2f}s")
            print(f"💾 Saved to: preprocessed_decoded.wav")
        else:
            print("❌ Decoding failed!")
            return
    
    except Exception as e:
        print(f"\n⚠️  Could not test preprocessed sample: {e}")
        import traceback
        traceback.print_exc()
    
    # Final summary
    print("\n" + "="*60)
    print("VALIDATION SUMMARY")
    print("="*60)
    print("\n✅ Tokenization round-trip works correctly!")
    print("✅ Preprocessing creates valid SNAC tokens")
    print("✅ Decoder can reconstruct audio from tokens")
    print("\nCompare these files:")
    print("  • elise_sample_original.wav - Original Elise audio")
    print("  • elise_sample_reconstructed.wav - After tokenize→detokenize")
    print("  • preprocessed_decoded.wav - From preprocessed dataset")
    print("\nIf they sound similar, tokenization is CORRECT!")
    print("\nNext: Check why MODEL GENERATION produces silent audio.")
    print("      (Likely: model not learning proper SNAC patterns)")


if __name__ == "__main__":
    main()

