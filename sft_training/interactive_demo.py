#!/usr/bin/env python3
"""
Interactive Orpheus TTS Demo
Chat with the model and hear responses
"""

from inference import OrpheusTTS
import os

def main():
    print("="*60)
    print(" Orpheus TTS Interactive Demo")
    print("="*60)
    print("\nLoading model (this may take a moment)...")
    
    # Initialize model
    tts = OrpheusTTS(
        checkpoint_path="/alloc/sft_training/checkpoints_4speakers/checkpoint-19480",
        device="cuda"
    )
    
    print("\n" + "="*60)
    print("Ready! Enter your text and I'll speak it.")
    print("Commands:")
    print("  /speaker <name>  - Change speaker (Aarvi, Asha, Bittu, Mira)")
    print("  /emotion <type>  - Set emotion (laugh, excited, or none)")
    print("  /save <filename> - Save last audio")
    print("  /quit           - Exit")
    print("="*60)
    
    # Default settings
    current_speaker = "Aarvi"
    current_emotion = None
    last_audio = None
    output_counter = 0
    
    while True:
        print(f"\n[{current_speaker}" + (f":{current_emotion}" if current_emotion else "") + "]")
        user_input = input(">>> ").strip()
        
        if not user_input:
            continue
        
        # Handle commands
        if user_input.startswith("/"):
            parts = user_input.split(maxsplit=1)
            command = parts[0].lower()
            
            if command == "/quit":
                print("Goodbye!")
                break
            
            elif command == "/speaker" and len(parts) > 1:
                speaker = parts[1].capitalize()
                if speaker in ["Aarvi", "Asha", "Bittu", "Mira"]:
                    current_speaker = speaker
                    print(f"✅ Speaker changed to: {current_speaker}")
                else:
                    print(f"❌ Unknown speaker: {speaker}")
            
            elif command == "/emotion" and len(parts) > 1:
                emotion = parts[1].lower()
                if emotion in ["laugh", "excited", "none"]:
                    current_emotion = None if emotion == "none" else emotion
                    print(f"✅ Emotion set to: {current_emotion or 'none'}")
                else:
                    print(f"❌ Unknown emotion: {emotion}")
            
            elif command == "/save" and len(parts) > 1:
                if last_audio is not None:
                    filename = parts[1]
                    if not filename.endswith('.wav'):
                        filename += '.wav'
                    import soundfile as sf
                    sf.write(filename, last_audio, 24000)
                    print(f"✅ Saved to: {filename}")
                else:
                    print("❌ No audio to save")
            
            else:
                print("❌ Unknown command")
        
        else:
            # Generate audio
            output_file = f"temp_output_{output_counter}.wav"
            print("🎵 Generating...")
            
            audio = tts.generate(
                text=user_input,
                speaker=current_speaker,
                emotion=current_emotion,
                output_path=output_file
            )
            
            if audio is not None:
                last_audio = audio
                output_counter += 1
                print(f"🔊 Playing: {output_file}")
                
                # Try to play audio (works on systems with aplay)
                try:
                    os.system(f"aplay {output_file} 2>/dev/null")
                except:
                    print(f"(Audio saved to {output_file} - play it manually)")
            else:
                print("❌ Generation failed")


if __name__ == "__main__":
    main()
