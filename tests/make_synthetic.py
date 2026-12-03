"""합성 데이터 생성 — 파이프라인 스모크 테스트용 (실제 촬영 전).

python tests/make_synthetic.py

data/processed/<클래스>/ 에 구분하기 쉬운 4종 이미지 60장씩 생성.
실제 촬영 데이터로 교체되면 이 스크립트는 필요 없음.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CLASSES, IMG_DIR, IMG_SIZE, SEED


def make(cls: str, rng: np.random.Generator) -> np.ndarray:
    s = IMG_SIZE
    if cls == "focusing":
        img = np.full((s, s, 3), (230, 220, 200), np.uint8)     # 밝은 책상
        cv2.rectangle(img, (45, 85), (179, 205), (165, 145, 115), -1)  # 큰 노트
        cv2.line(img, (55, 115), (165, 120), (80, 70, 60), 3)
        cv2.line(img, (55, 150), (165, 155), (80, 70, 60), 3)
    elif cls == "drowsy":
        img = np.full((s, s, 3), (45, 55, 75), np.uint8)        # 어두운 배경
        cv2.ellipse(img, (112, 145), (55, 80), 15, 0, 360, (25, 30, 45), -1)  # 큰 숙인 머리
    elif cls == "phone":
        img = np.full((s, s, 3), (90, 90, 100), np.uint8)       # 차가운 회색 배경
        cv2.rectangle(img, (80, 80), (145, 185), (255, 255, 255), -1)  # 큰 흰 화면
        cv2.rectangle(img, (75, 75), (150, 190), (60, 60, 70), 5)
    else:  # absent
        img = np.full((s, s, 3), (8, 8, 8), np.uint8)           # 거의 순흑
    noise = rng.integers(-12, 12, img.shape, np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def main():
    rng = np.random.default_rng(SEED)
    n = 60
    for cls in CLASSES:
        d = IMG_DIR / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(n):
            img = make(cls, rng)
            cv2.imwrite(str(d / f"{i:06d}.jpg"), img,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(f"  {cls}: {n}장")
    print(f"합성 데이터 {n * len(CLASSES)}장 → {IMG_DIR}")


if __name__ == "__main__":
    main()
