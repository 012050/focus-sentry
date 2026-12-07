"""클래스별 이미지 컨택트 시트(그리드) 생성 — 일괄 육안 검수용.

python scripts/make_contact_sheets.py

data/processed/<클래스>/*.jpg → data/contact_sheets/<클래스>_p0.png, _p1, ...
64장(8×8)당 1시트, 각 칸에 파일 인덱스(왼쪽) 표시.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CLASSES, IMG_DIR, IMG_SIZE, ROOT

COLS, ROWS = 8, 8
PER = COLS * ROWS  # 64


def make_sheet(images: list[tuple[int, np.ndarray]], out: Path):
    """images: (인덱스, 224×224 BGR). 빈 칸은 검은색."""
    cell = IMG_SIZE + 22  # 라벨 공간
    sheet = np.zeros((ROWS * cell, COLS * cell, 3), np.uint8)
    sheet[:] = (40, 40, 40)
    for pos, (idx, img) in enumerate(images[:PER]):
        r, c = divmod(pos, COLS)
        y0, x0 = r * cell + 22, c * cell
        sheet[y0:y0 + IMG_SIZE, x0:x0 + IMG_SIZE] = img
        cv2.putText(sheet, str(idx), (x0 + 4, y0 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
    cv2.imwrite(str(out), sheet)
    return len(images[:PER])


def main():
    out_dir = ROOT / "data" / "contact_sheets"
    out_dir.mkdir(parents=True, exist_ok=True)
    for cls in CLASSES:
        d = IMG_DIR / cls
        files = sorted(d.glob("*.jpg"))
        if not files:
            print(f"[{cls}] 이미지 없음")
            continue
        n_sheets = 0
        for p in range(0, len(files), PER):
            chunk = []
            for i, f in enumerate(files[p:p + PER]):
                idx = p + i
                img = cv2.imread(str(f))
                if img is not None:
                    chunk.append((idx, cv2.resize(img, (IMG_SIZE, IMG_SIZE))))
            name = out_dir / f"{cls}_p{n_sheets}.png"
            n = make_sheet(chunk, name)
            print(f"[{cls}] {name.name}: {n}장 (인덱스 {p}~{p + n - 1})")
            n_sheets += 1
    print(f"\n완료 → {out_dir}")


if __name__ == "__main__":
    main()
