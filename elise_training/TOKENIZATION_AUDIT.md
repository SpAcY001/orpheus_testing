# SNAC Tokenization Audit

## Critical Discovery: Token Offset Mapping is WRONG

### Reference Implementation (tokenise_speech_dataset.ipynb lines 113-120)

```python
for i in range(codes[0].shape[1]):  # i = frame index
    all_codes.append(codes[0][0][i].item() + 128266)              # Position 0: L0[i] + 0*4096
    all_codes.append(codes[1][0][2*i].item() + 128266 + 4096)     # Position 1: L1[2i] + 1*4096
    all_codes.append(codes[2][0][4*i].item() + 128266 + 2*4096)   # Position 2: L2[4i] + 2*4096
    all_codes.append(codes[2][0][4*i+1].item() + 128266 + 3*4096) # Position 3: L2[4i+1] + 3*4096
    all_codes.append(codes[1][0][2*i+1].item() + 128266 + 4*4096) # Position 4: L1[2i+1] + 4*4096
    all_codes.append(codes[2][0][4*i+2].item() + 128266 + 5*4096) # Position 5: L2[4i+2] + 5*4096
    all_codes.append(codes[2][0][4*i+3].item() + 128266 + 6*4096) # Position 6: L2[4i+3] + 6*4096
```

**Key insight**: Offset is based on POSITION in frame (0-6), NOT layer index!

### Our Current Implementation (WRONG)

```python
for frame_idx in range(num_frames):
    for layer_idx in range(num_layers):
        code = codes[layer_idx][0, frame_idx].item()
        token_id = SNAC_OFFSET + (layer_idx * SNAC_CODEBOOK_SIZE) + code  # WRONG!
```

We're using `layer_idx * 4096` but should use `position_in_frame * 4096`.

### Correct Mapping Per Frame

7 tokens per frame with specific layer/time assignments:
- Token 0: Layer 0, time i → offset 0*4096 = 0
- Token 1: Layer 1, time 2i → offset 1*4096 = 4096  
- Token 2: Layer 2, time 4i → offset 2*4096 = 8192
- Token 3: Layer 2, time 4i+1 → offset 3*4096 = 12288
- Token 4: Layer 1, time 2i+1 → offset 4*4096 = 16384
- Token 5: Layer 2, time 4i+2 → offset 5*4096 = 20480
- Token 6: Layer 2, time 4i+3 → offset 6*4096 = 24576

## Impact

- **Preprocessing**: Generates wrong token IDs (scrambled layer assignments)
- **Decoding**: Cannot reconstruct correct audio (layer mismatch)
- **Result**: Poor quality, buzzy audio

## Fix Required

Update `preprocess_elise.py` encode_audio_to_snac() to match reference exactly.
