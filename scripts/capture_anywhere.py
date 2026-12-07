"""웹캠 촬영 — 어디서든 단독 실행 (의존성: opencv-python 만).

데스크톱 SSH 환경에서는 노트북(카메라 있는 쪽)에서 실행하세요.

  # 노트북에서
  pip install opencv-python
  python capture_anywhere.py --class focusing --seconds 45
  python capture_anywhere.py --class drowsy   --seconds 45
  python capture_anywhere.py --class phone    --seconds 45
  python capture_anywhere.py --class absent   --seconds 45

  # 같은 포즈로 연속 3회 (사이에 10초 휴식)
  python capture_anywhere.py --class focusing --seconds 45 --takes 3

  # SSH 원격 실행 (미리보기 창 없음 — 데스크톱 에이전트가 돌림)
  python capture_anywhere.py --class absent --seconds 45 --headless --takes 2

저장 위치: <스크립트와 같은 폴더>/videos/<클래스명>/video_YYYYmmdd_HHMMSS.mp4

촬영 후 데스크톱으로 전송 (노트북 PowerShell):
  scp -r videos\\* earth@데스크톱IP:C:/com/codes/focus-sentry/data/raw/videos/
  ※ videos 폴더 안의 클래스 폴더(focusing/ 등)가 raw/videos/ 바로 아래에
    들어가야 extract_frames.py --all 이 인식합니다.
"""
import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

CLASSES = ["focusing", "drowsy", "phone", "absent"]

HINTS = {
    "focusing": "정면, 책·노트 보며 읽기 / 필기 / 노트북 화면 보기",
    "drowsy": "고개 천천히 숙임, 눈 감음, 팔 위에 고개 올리기 (마지막에 촬영)",
    "phone": "휴대폰 한손·양손 들고 화면 보기, 책상 위에 놓고 보기",
    "absent": "사람 없이 빈 자리 (책·노트·노트북은 놓아두기)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--class", dest="cls", required=True, choices=CLASSES)
    ap.add_argument("--seconds", type=int, default=45)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--camera", type=int, default=0, help="카메라 인덱스")
    ap.add_argument("--outdir", type=Path, default=Path(__file__).parent / "videos",
                    help="저장 폴더 (기본: 스크립트 옆 videos/)")
    ap.add_argument("--headless", action="store_true",
                    help="미리보기 창 없이 녹화 (SSH 원격 실행용)")
    ap.add_argument("--takes", type=int, default=1,
                    help="연속 녹화 횟수 (같은 포즈 유지, 사이에 --gap 쉬기)")
    ap.add_argument("--gap", type=int, default=10,
                    help="녹화 사이의 휴식 초 (예: 자세 바꾸는 시간)")
    args = ap.parse_args()

    print(f"\n=== {args.cls} ===  {HINTS[args.cls]}")
    print(f"저장: {args.outdir / args.cls}  (takes={args.takes}, headless={args.headless})")

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"카메라 {args.camera}를 열 수 없습니다.")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_FPS, args.fps)

    out_dir = args.outdir / args.cls
    out_dir.mkdir(parents=True, exist_ok=True)

    saved = []
    try:
        for take in range(1, args.takes + 1):
            if take > 1:
                print(f"--- {args.gap}초 후 {take}/{args.takes}회차 시작 ---")
                time.sleep(args.gap)

            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            suffix = f"_{take}" if args.takes > 1 else ""
            out_path = out_dir / f"video_{stamp}{suffix}.mp4"
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                     args.fps, (args.width, args.height))

            # 3초 카운트다운 (headless면 미리보기 없이 대기)
            end = time.time() + 3
            while time.time() < end:
                ok, frame = cap.read()
                if not ok:
                    break
                if args.headless:
                    time.sleep(max(0, end - time.time()))
                    break
                cv2.putText(frame, f"{int(end - time.time()) + 1}", (20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 4)
                cv2.imshow("capture", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    raise SystemExit("취소됨")

            # 촬영
            end = time.time() + args.seconds
            while time.time() < end:
                ok, frame = cap.read()
                if not ok:
                    break
                if not args.headless:
                    remain = int(end - time.time())
                    cv2.putText(frame, f"{args.cls}  {remain}s", (20, 60),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 2)
                    cv2.imshow("capture", frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("중지 (Q)")
                        break
                else:
                    time.sleep(1 / args.fps)
                writer.write(frame)
            writer.release()
            n = out_path.stat().st_size / 1024 / 1024
            print(f"완료 {take}/{args.takes}: {out_path}  ({n:.1f} MB)")
            saved.append(out_path)
    finally:
        if not args.headless:
            cv2.destroyAllWindows()
        cap.release()

    print("다음 클래스: " + " → ".join(
        c for c in CLASSES if c != args.cls))


if __name__ == "__main__":
    main()
