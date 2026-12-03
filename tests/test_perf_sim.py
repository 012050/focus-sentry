"""성능 평가표 (계획서 p.10) — 판정 엔진 레벨 시뮬레이션.

실데이터·모델이 필요 없는 엔진 자체의 안정성·경고 성공률을 자동 측정.
최종 성적은 실데이터로 재측정 (이 결과는 파이프라인 건전성 확인용).

python tests/test_perf_sim.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from decision import DecisionEngine

T0 = 1000.0
STEP = 0.2  # 5fps 가정


def run_stream(engine, segments, conf=0.95, noise=None, rng=None):
    """segments: [(seconds, label)] 순서대로 feed. noise=0~1 (오분류 확률)."""
    warns = []
    t = engine._last_t or T0
    for dur, label in segments:
        n = int(dur / STEP)
        for _ in range(n):
            t += STEP
            lab = label
            if noise is not None and rng is not None:
                if rng.random() < noise:
                    lab = np.random.choice(["drowsy", "phone", "absent"])
            warns += engine.feed(lab, conf, t)
    return warns


def warning_success_rate(trials=20):
    """졸음·휴대폰 10초+ 지속 시 경고 성공률 (계획서: 20회 시험, 90%↑ 목표)."""
    ok = 0
    for i in range(trials):
        eng = DecisionEngine()
        eng.start(T0)
        target = "drowsy" if i % 2 == 0 else "phone"
        run_stream(eng, [(5, "focusing"), (12, target)])
        fired = any(w.kind == target for w in eng.warnings)
        ok += fired
    rate = ok / trials
    print(f"경고 성공률: {ok}/{trials} = {rate:.0%}  (목표 90%↑: "
          f"{'PASS' if rate >= 0.9 else 'FAIL'})")
    return rate


def stability_false_warnings(minutes=10, noise=0.15, seed=0):
    """10분 집중 유지 시 잘못된 경고 횟수 (계획서: 1회 이하 목표).

    noise: 집중 중 다른 클래스로 오분류되는 프레임 비율.
    10프레임 다수결 + 10초 지속 규칙이 흡수해야 한다.
    """
    rng = np.random.default_rng(seed)
    eng = DecisionEngine()
    eng.start(T0)
    run_stream(eng, [(minutes * 60, "focusing")], noise=noise, rng=rng)
    n_false = sum(1 for w in eng.warnings if w.kind in ("drowsy", "phone"))
    verdict = "PASS" if n_false <= 1 else "FAIL"
    print(f"안정성 (10분 집중, 오분류 {noise:.0%}): 잘못된 경고 {n_false}회 "
          f"(목표 1회 이하: {verdict})")
    return n_false


def main():
    print("=== 성능 평가표 — 판정 엔진 시뮬레이션 ===\n")
    r = warning_success_rate(20)
    print()
    f = stability_false_warnings(10, noise=0.15)
    print()
    # 더 높은 노이즈 스트레스 테스트 (참고)
    for noise in (0.3, 0.5):
        stability_false_warnings(10, noise=noise)
    print("\n✅ 시뮬레이션 완료 (실데이터 기반 최종 측정은 train.py/video_eval.py)")


if __name__ == "__main__":
    main()
