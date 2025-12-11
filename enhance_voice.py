#!/usr/bin/env python3
"""
Voice Enhancement Script using VoiceFixer
- Removes background noise
- Enhances voice quality  
- Upsamples to 44.1kHz
"""

import os
import argparse
from pathlib import Path

def enhance_with_voicefixer(input_path: str, output_path: str, mode: int = 0):
    """
    Enhance voice using VoiceFixer (original)
    mode: 0 = original, 1 = medium, 2 = high quality
    """
    from voicefixer import VoiceFixer
    
    vf = VoiceFixer()
    vf.restore(
        input=input_path,
        output=output_path,
        cuda=False,  # Set True if you have GPU
        mode=mode
    )
    print(f"Enhanced audio saved to: {output_path}")

def enhance_with_voicefixer2(input_path: str, output_path: str):
    """
    Enhance voice using VoiceFixer 2 (newer version)
    """
    from voicefixer2 import VoiceFixer2
    
    vf2 = VoiceFixer2()
    vf2.restore(
        input=input_path,
        output=output_path,
        use_cuda=False  # Set True if you have GPU
    )
    print(f"Enhanced audio saved to: {output_path}")

def enhance_with_resemble(input_path: str, output_path: str):
    """
    Alternative: Resemble AI Enhancer (another good option)
    """
    from resemble_enhance.enhancer.inference import denoise, enhance
    import torchaudio
    
    audio, sr = torchaudio.load(input_path)
    
    # Denoise and enhance
    denoised, sr_out = denoise(audio, sr)
    enhanced, sr_out = enhance(denoised, sr_out, solver="midpoint", nfe=64, tau=0.5)
    
    torchaudio.save(output_path, enhanced, sr_out)
    print(f"Enhanced audio saved to: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="Enhance voice audio")
    parser.add_argument("input", help="Input audio file path")
    parser.add_argument("-o", "--output", help="Output audio file path")
    parser.add_argument("-m", "--method", choices=["voicefixer", "voicefixer2", "resemble"], 
                        default="voicefixer", help="Enhancement method")
    parser.add_argument("--mode", type=int, default=0, choices=[0, 1, 2],
                        help="VoiceFixer mode: 0=original, 1=medium, 2=high")
    parser.add_argument("--gpu", action="store_true", help="Use GPU acceleration")
    
    args = parser.parse_args()
    
    input_path = args.input
    if not os.path.exists(input_path):
        print(f"Error: Input file not found: {input_path}")
        return
    
    # Generate output path if not specified
    if args.output:
        output_path = args.output
    else:
        p = Path(input_path)
        output_path = str(p.parent / f"{p.stem}_enhanced{p.suffix}")
    
    print(f"Input: {input_path}")
    print(f"Output: {output_path}")
    print(f"Method: {args.method}")
    
    if args.method == "voicefixer":
        enhance_with_voicefixer(input_path, output_path, args.mode)
    elif args.method == "voicefixer2":
        enhance_with_voicefixer2(input_path, output_path)
    elif args.method == "resemble":
        enhance_with_resemble(input_path, output_path)

if __name__ == "__main__":
    main()
