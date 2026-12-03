"""경고음(wav) 생성 — numpy 합성 (외부 오디오 파일 불필요).

python scripts/make_sound.py   →  assets/warning.wav (1.2초, 2-tone 삐삐)
"""
import sys
import wave
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import ASSET_DIR


def main():
    sr = 44100
    dur = 1.2
    n = int(sr * dur)
    t = np.arange(n) / sr

    # 2음 피프(880Hz → 660Hz)
    seg = int(sr * 0.55)
    freqs = np.concatenate([
        np.full(seg, 880.0),
        np.full(n - seg, 660.0),
    ])
    tone = np.sin(2 * np.pi * freqs * t)

    # 각 세그먼트별 페이드 인/아웃 (팝소음 방지)
    fade = int(sr * 0.02)
    env = np.ones(n)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    env[seg - fade:seg + fade] = np.linspace(1, 0.3, 2 * fade)  # 음 전환

    pcm = (tone * env * 0.5 * 32767).astype(np.int16)

    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    path = ASSET_DIR / "warning.wav"
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes(pcm.tobytes())
    print(f"생성: {path}")


if __name__ == "__main__":
    main()
