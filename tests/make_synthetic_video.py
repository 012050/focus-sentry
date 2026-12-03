"""상태 전환 합성 영상 생성 — 비디오 평가 E2E 테스트용.

python tests/make_synthetic_video.py

시나리오 (15fps, 125초):
    0–8s   집중        (8s)
    8–20s  휴대폰      (12s → 10초 규칙 발동, 경고 1회 기대)
    20–28s 집중        (8s)
    28–42s 졸음        (14s → 10초 규칙 발동, 경고 1회 기대)
    42–52s 집중        (10s)
    52–115s 자리 비움  (63s → 1분 규칙 발동, 자동 일시정지 기대)
    115–125s 집중      (10s → 복귀 시 재시작 기대)

저장: data/raw/videos/eval_synthetic.mp4
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import IMG_SIZE, RAW_VIDEO_DIR

# tests/make_synthetic.py의 이미지 생성 재사용
from tests.make_synthetic import make as make_frame

SEGMENTS = [
    (8.0, "focusing"),
    (12.0, "phone"),
    (8.0, "focusing"),
    (14.0, "drowsy"),
    (10.0, "focusing"),
    (63.0, "absent"),
    (10.0, "focusing"),
]
FPS = 15


def main():
    out_dir = RAW_VIDEO_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "eval_synthetic.avi"  # MJPG는 AVI 컨테이너에서만 지원

    writer = cv2.VideoWriter(
        str(out), cv2.VideoWriter_fourcc(*"MJPG"), FPS,
        (IMG_SIZE, IMG_SIZE))
    if not writer.isOpened():  # MJPG 미지원 환경 폴백
        out = out_dir / "eval_synthetic.mp4"
        writer = cv2.VideoWriter(
            str(out), cv2.VideoWriter_fourcc(*"mp4v"), FPS,
            (IMG_SIZE, IMG_SIZE))

    rng = np.random.default_rng(0)
    for dur, cls in SEGMENTS:
        n = int(dur * FPS)
        for _ in range(n):
            writer.write(make_frame(cls, rng))
        print(f"  {cls}: {dur}s")

    writer.release()
    total = sum(d for d, _ in SEGMENTS)
    print(f"생성: {out} ({total}s @ {FPS}fps)")


if __name__ == "__main__":
    main()
