"""
generate_alarm.py  —  Helper script to generate a simple alarm.wav file
using Python's built-in 'wave' and 'struct' modules (no external libraries).

Run once:  python generate_alarm.py
"""

import wave
import struct
import math
import os

OUTPUT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "alarm.wav")

SAMPLE_RATE  = 44100   # Hz
DURATION     = 1.5     # seconds total (3 × 0.5s beeps)
AMPLITUDE    = 22000   # 0–32767 range

def generate_alarm_wav(path: str):
    """Generate a 3-beep alarm WAV file."""
    frames = []
    t_total = 0.0

    # Sequence: beep (440 Hz) / silence / beep (880 Hz) / silence / beep (1320 Hz)
    segments = [
        (0.25, 440),   # beep 1
        (0.05, 0),     # gap
        (0.25, 880),   # beep 2
        (0.05, 0),     # gap
        (0.25, 1320),  # beep 3
        (0.05, 0),     # trail
    ]

    for duration, freq in segments:
        num_samples = int(SAMPLE_RATE * duration)
        for i in range(num_samples):
            t = i / SAMPLE_RATE
            if freq == 0:
                sample = 0
            else:
                # Sine wave with linear fade-in/fade-out to avoid clicks
                envelope = min(1.0, min(t / 0.01, (duration - t) / 0.01))
                sample   = int(AMPLITUDE * envelope * math.sin(2 * math.pi * freq * t))
            frames.append(struct.pack("<h", sample))

    with wave.open(path, "w") as wf:
        wf.setnchannels(1)           # Mono
        wf.setsampwidth(2)           # 16-bit
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(b"".join(frames))

    print(f"[OK] alarm.wav generated -> {path}")


if __name__ == "__main__":
    generate_alarm_wav(OUTPUT_PATH)
