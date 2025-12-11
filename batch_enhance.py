#!/usr/bin/env python3
"""
Batch Voice Enhancement using VoiceFixer
- Processes all audio files in a folder
- Removes background noise
- Upsamples to 44.1kHz
"""

import os
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm

def enhance_single_file(vf, input_path: str, output_path: str, mode: int, use_cuda: bool):
    """Enhance a single audio file"""
    try:
        vf.restore(
            input=input_path,
            output=output_path,
            cuda=use_cuda,
            mode=mode
        )
        return input_path, True, None
    except Exception as e:
        return input_path, False, str(e)

def batch_enhance(input_dir: str, output_dir: str, mode: int = 0, use_cuda: bool = False, 
                  extensions: tuple = ('.wav', '.mp3', '.flac', '.ogg')):
    """
    Batch enhance all audio files in a directory
    """
    from voicefixer import VoiceFixer
    
    input_path = Path(input_dir)
    output_path = Path(output_dir)
    
    # Create output directory
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Find all audio files
    audio_files = []
    for ext in extensions:
        audio_files.extend(input_path.glob(f'*{ext}'))
        audio_files.extend(input_path.glob(f'*{ext.upper()}'))
    
    if not audio_files:
        print(f"No audio files found in {input_dir}")
        return
    
    print(f"Found {len(audio_files)} audio files")
    print(f"Output directory: {output_dir}")
    print(f"Mode: {mode}, CUDA: {use_cuda}")
    print("-" * 50)
    
    # Initialize VoiceFixer
    print("Loading VoiceFixer model...")
    vf = VoiceFixer()
    
    # Process files with progress bar
    success_count = 0
    fail_count = 0
    failed_files = []
    
    for audio_file in tqdm(audio_files, desc="Enhancing"):
        output_file = output_path / f"{audio_file.stem}_enhanced.wav"
        
        try:
            vf.restore(
                input=str(audio_file),
                output=str(output_file),
                cuda=use_cuda,
                mode=mode
            )
            success_count += 1
        except Exception as e:
            fail_count += 1
            failed_files.append((audio_file.name, str(e)))
    
    # Summary
    print("-" * 50)
    print(f"Completed: {success_count}/{len(audio_files)} files")
    if failed_files:
        print(f"Failed: {fail_count} files")
        for name, error in failed_files[:5]:
            print(f"  - {name}: {error}")
        if len(failed_files) > 5:
            print(f"  ... and {len(failed_files) - 5} more")

def main():
    parser = argparse.ArgumentParser(description="Batch enhance voice audio files")
    parser.add_argument("input_dir", help="Input directory containing audio files")
    parser.add_argument("-o", "--output_dir", help="Output directory (default: input_dir_enhanced)")
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1, 2],
                        help="VoiceFixer mode: 0=original, 1=medium, 2=high quality")
    parser.add_argument("--gpu", action="store_true", help="Use GPU acceleration")
    
    args = parser.parse_args()
    
    input_dir = args.input_dir
    if not os.path.isdir(input_dir):
        print(f"Error: Input directory not found: {input_dir}")
        return
    
    # Generate output directory if not specified
    if args.output_dir:
        output_dir = args.output_dir
    else:
        output_dir = str(Path(input_dir).parent / f"{Path(input_dir).name}_enhanced")
    
    batch_enhance(
        input_dir=input_dir,
        output_dir=output_dir,
        mode=args.mode,
        use_cuda=args.gpu
    )

if __name__ == "__main__":
    main()
