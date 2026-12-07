"""영상 → 학습용 프레임 추출 (계획서 p.4: 초당 5장).

사용법:
    # 개별 영상
    python scripts/extract_frames.py --video data/raw/videos/focusing/video_xxx.mp4

    # data/raw/videos 아래 모든 영상 일괄 처리
    python scripts/extract_frames.py --all

저장 위치: data/processed/<클래스명>/000001.jpg (224×224 리사이즈)
"""
import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CLASSES, IMG_DIR, IMG_SIZE, RAW_VIDEO_DIR


def extract(video: Path, cls: str, target_fps: float = 5.0) -> int:
    """하나의 영상에서 target_fps로 프레임을 추출해 저장."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"  [skip] 열 수 없음: {video.name}")
        return 0

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / target_fps))  # 예: 15fps → 3번 건너뛰기

    out_dir = IMG_DIR / cls
    out_dir.mkdir(parents=True, exist_ok=True)

    idx = 0
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
            cv2.imwrite(str(out_dir / f"{video.stem}_{saved:04d}.jpg"), frame,
                        [cv2.IMWRITE_JPEG_QUALITY, 90])
            saved += 1
        idx += 1

    cap.release()
    print(f"  {video.name}: {saved}장 추출 → {out_dir.name}/")
    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", type=Path, help="단일 영상 경로")
    ap.add_argument("--all", action="store_true",
                    help="data/raw/videos 아래 전체 영상 처리")
    ap.add_argument("--fps", type=float, default=5.0, help="목표 추출 fps")
    args = ap.parse_args()

    if args.video:
        cls = args.video.parent.name
        if cls not in CLASSES:
            raise SystemExit(f"클래스 폴더로 인식 불가: {cls}")
        extract(args.video, cls, args.fps)
    elif args.all:
        total = 0
        for cls in CLASSES:
            vids = sorted((RAW_VIDEO_DIR / cls).glob("*.mp4")) if (RAW_VIDEO_DIR / cls).exists() else []
            for v in vids:
                total += extract(v, cls, args.fps)
        print(f"전체 {total}장 추출 완료.")
        _report_counts()
    else:
        ap.print_help()


def _report_counts():
    """클래스별 이미지 수 요약 (목표: 클래스당 300~500장)."""
    print("\n클래스별 이미지 수 (목표 300~500장):")
    for cls in CLASSES:
        n = len(list((IMG_DIR / cls).glob("*.jpg"))) if (IMG_DIR / cls).exists() else 0
        flag = "OK" if 300 <= n <= 500 else ("+보강" if n < 300 else "")
        print(f"  {cls:<10} {n:>5}장  {flag}")


if __name__ == "__main__":
    main()
