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
        img = np.full((s, s, 3), (225, 215, 195), np.uint8)     # 밝은 책상
        cv2.rectangle(img, (50, 90), (174, 200), (160, 140, 110), -1)  # 노트
        cv2.line(img, (60, 120), (160, 125), (80, 70, 60), 2)
    elif cls == "drowsy":
        img = np.full((s, s, 3), (45, 55, 75), np.uint8)        # 어두운 배경
        cv2.ellipse(img, (112, 150), (45, 70), 15, 0, 360, (30, 35, 50), -1)  # 숙인 머리
    elif cls == "phone":
        img = np.full((s, s, 3), (120, 115, 110), np.uint8)     # 회색 배경
        cv2.rectangle(img, (95, 100), (135, 170), (250, 250, 255), -1)  # 휴대폰 화면
        cv2.rectangle(img, (90, 95), (140, 175), (90, 85, 80), 3)
    else:  # absent
        img = np.full((s, s, 3), (18, 18, 18), np.uint8)        # 빈 자리
    noise = rng.integers(-18, 18, img.shape, np.int16)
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
