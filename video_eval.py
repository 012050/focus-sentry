"""녹화 영상 전체를 판정 파이프라인으로 처리 (카메라 없이 테스트/평가).

evaluate_video(path, model) → dict:
    - summary   : DecisionEngine.summary() (집중 시간·비율·경고 등)
    - timeline  : [(시각초, 상태)] 상태 변경 이력
    - video_fps : 원본 영상 fps
    - proc_fps  : 실제 처리 속도와 영상 재생 배속 (e.g. 25x = 25배속 처리)

사용법:
    python video_eval.py data/raw/videos/test.mp4
"""
from __future__ import annotations

import time

import cv2

from config import MODEL_DIR
from decision import DecisionEngine, fmt_time
from inference import Inference


def evaluate_video(video_path: str,
                   inf: Inference | None = None,
                   threshold: float = 0.8) -> dict:
    """영상을 프레임 단위로 인퍼런스 + 판정. (진행 콜백 없음, 스크립트용)"""
    return evaluate_video_with_progress(video_path, inf,
                                        progress=None, threshold=threshold)


def evaluate_video_with_progress(video_path: str,
                                 inf: Inference | None = None,
                                 progress=None,
                                 threshold: float = 0.8) -> dict:
    """progress(done, total) 콜백이 있으면 호출 (Streamlit st.progress 등)."""
    inf = inf or Inference(str(MODEL_DIR / "best.pt"))
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"영상을 열 수 없습니다: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    engine = DecisionEngine(threshold=threshold)
    engine.start(0.0)  # 영상 시간 기준 (0초 시작)

    t0 = time.perf_counter()
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        now = i / fps
        label, conf, _ = inf.frame(frame)
        engine.feed(label, conf, now)
        i += 1
        if progress and i % 30 == 0:
            progress(i, total)
    cap.release()

    wall = time.perf_counter() - t0
    return {
        "summary": engine.summary(),
        "timeline": engine.timeline,
        "warnings": engine.warnings,
        "video_fps": fps,
        "video_duration": total / fps,
        "frames": i,
        "wall_seconds": wall,
        "proc_fps": i / wall if wall > 0 else 0.0,
    }


def print_report(res: dict):
    s = res["summary"]
    print(f"\n영상: {res['frames']}프레임 / {res['video_duration']:.0f}s "
          f"({res['video_fps']:.0f}fps)")
    print(f"처리: {res['wall_seconds']:.1f}s → {res['proc_fps']:.1f} FPS "
          f"({res['proc_fps'] / res['video_fps']:.0f}배속)")
    print(f"\n총 시간 {fmt_time(s['elapsed'])} | 순수 집중 "
          f"{fmt_time(s['focus_seconds'])} ({s['focus_ratio']:.0%}) | "
          f"휴대폰 {s['phone_count']}회 | 경고 {s['warning_count']}건 | "
          f"일시정지 {s['paused_seconds']:.0f}s")
    print("상태별:", {k: f"{v:.0f}s" for k, v in s["state_seconds"].items()})
    if res["warnings"]:
        print("\n경고 이력:")
        for w in res["warnings"]:
            print(f"  [{w.t:7.1f}s] {w.kind}: {w.message}")
    if res["timeline"]:
        print("\n타임라인:")
        prev_t, prev_state = res["timeline"][0]
        for t, state in res["timeline"][1:]:
            print(f"  {fmt_time(prev_t)} → {fmt_time(t)}: {prev_state} "
                  f"({t - prev_t:.0f}s)")
            prev_t, prev_state = t, state
        print(f"  {fmt_time(prev_t)} → {fmt_time(res['video_duration'])}: "
              f"{prev_state} ({res['video_duration'] - prev_t:.0f}s)")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("video", help="영상 경로")
    ap.add_argument("--threshold", type=float, default=0.8,
                    help="확률 임계값 (기본 0.8, 합성 모델 테스트 시 0.6)")
    args = ap.parse_args()
    result = evaluate_video(args.video, threshold=args.threshold)
    print(f"임계값: {args.threshold}")
    print_report(result)
