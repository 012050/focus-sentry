"""웹캠으로 클래스별 원본 영상 촬영.

사용법:
    python scripts/capture.py --class focusing --seconds 45
    python scripts/capture.py --class drowsy   --seconds 45 --fps 15

저장 위치: data/raw/videos/<클래스명>/video_YYYYmmdd_HHMMSS.mp4

Tip: 조원 2명이 조명·각도·배경·안경 여부를 바꿔 가며 반복 촬영하면
     클래스당 300~500장(≈2~4분 영상) 확보.
"""
import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from config import CLASSES, RAW_VIDEO_DIR


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="cls", required=True, choices=CLASSES,
                    help="촬영할 클래스 이름")
    ap.add_argument("--seconds", type=int, default=45, help="촬영 길이(초)")
    ap.add_argument("--fps", type=int, default=15, help="녹화 fps")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--camera", type=int, default=0, help="카메라 인덱스")
    args = ap.parse_args()

    out_dir = RAW_VIDEO_DIR / args.cls
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"video_{datetime.now():%Y%m%d_%H%M%S}.mp4"

    cap = cv2.VideoCapture(args.camera, cv2.CAP_DSHOW)
    if not cap.isOpened():
        raise SystemExit(f"카메라 {args.camera}를 열 수 없습니다.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, args.fps,
                             (args.width, args.height))

    print(f"촬영 시작: {out_path.name} ({args.seconds}초)")
    print("3초 뒤 시작 ...")
    end = time.time() + 3
    while time.time() < end:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.putText(frame, "3s", (20, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 3)
        cv2.imshow("capture", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            raise SystemExit("취소")

    end = time.time() + args.seconds
    try:
        while time.time() < end:
            ok, frame = cap.read()
            if not ok:
                break
            remain = int(end - time.time())
            cv2.putText(frame, f"{args.cls} {remain}s", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)
            writer.write(frame)
            cv2.imshow("capture", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cv2.destroyAllWindows()
        writer.release()
        cap.release()

    print(f"완료: {out_path}")


if __name__ == "__main__":
    main()
