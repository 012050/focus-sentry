"""GPU 인퍼런스 FPS 벤치마크 (성능 평가표 p.10: 5 FPS 목표).

python tests/bench_inference.py [--frames 100]

합성 224×224 프레임 N개를 연속 인퍼런스 해 초당 처리 프레임 수 측정.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from inference import Inference


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=100)
    args = ap.parse_args()

    inf = Inference()
    print(f"device: {inf.device}")

    rng = np.random.default_rng(0)
    frame = rng.integers(0, 255, (224, 224, 3), dtype=np.uint8)

    # 워밍업 (커널 컴파일 제외)
    for _ in range(10):
        label, conf, _ = inf.frame(frame)
    print(f"첫 판정 예시: {label} ({conf:.2f})")

    n = args.frames
    t0 = time.perf_counter()
    last = (None, 0.0)
    for _ in range(n):
        last = inf.frame(frame)[:2]
    dt = time.perf_counter() - t0

    fps = n / dt
    print(f"{n}프레임 / {dt:.2f}s → {fps:.1f} FPS (목표 5 FPS↑: "
          f"{'PASS' if fps >= 5 else 'FAIL'})")
    print(f"프레임당 지연: {1000 / fps:.1f} ms")


if __name__ == "__main__":
    main()
