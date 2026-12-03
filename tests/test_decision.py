"""상태 판정 엔진 로직 스모크 테스트 (모델 불필요).

python tests/test_decision.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from decision import DecisionEngine, fmt_time

T = 1000.0  # 기준 시각


def feed_for(engine: DecisionEngine, label: str, seconds: float,
             step: float = 0.2, conf: float = 0.95):
    """지정된 상태로 지정 시간 feed."""
    t = engine._last_t or T
    n = int(seconds / step)
    warns = []
    for _ in range(n):
        t += step
        warns += engine.feed(label, conf, t)
    return warns


def main():
    eng = DecisionEngine()
    eng.start(T)
    assert eng.state == "focusing"

    # 1) 집중 5초 → 순수 집중 시간 누적
    feed_for(eng, "focusing", 5)
    assert abs(eng.focus_seconds - 5) < 0.5, eng.focus_seconds
    assert eng.state == "focusing"

    # 2) 낮은 확률 프레임 → 상태 유지 (임계값 미만 무시)
    eng.feed("phone", 0.5, eng._last_t + 0.2)
    eng.feed("phone", 0.4, eng._last_t + 0.2)
    assert eng.state == "focusing", "임계값 미만은 판정에 영향 없어야 함"

    # 3) 휴대폰 13초 → 경고 + 횟수 1 (다수결 확정 2초 지연 감안)
    warns = feed_for(eng, "phone", 13)
    assert eng.state == "phone"
    assert len(warns) == 1 and warns[0].kind == "phone", warns
    assert eng.phone_count == 1

    # 4) 같은 에피소드 내 재경고 없음
    warns = feed_for(eng, "phone", 5)
    assert len(warns) == 0, "에피소드당 경고 1회만"

    # 5) 복귀 후 다시 휴대폰 → 2회
    feed_for(eng, "focusing", 3)
    warns = feed_for(eng, "phone", 13)
    assert eng.phone_count == 2 and len(warns) == 1

    # 6) 졸음 13초 → 졸음 경고 1회
    warns = feed_for(eng, "drowsy", 13)
    assert eng.state == "drowsy"
    assert len(warns) == 1 and warns[0].kind == "drowsy"

    # 7) 자리 비움 65초 → 자동 일시정지, 복귀 시 해제
    feed_for(eng, "absent", 65)
    assert eng.paused, "자리 비움 1분 → 일시정지"
    p0 = eng.paused_seconds
    feed_for(eng, "absent", 5)
    assert eng.paused and eng.paused_seconds > p0, "일시정지 시간 누적"
    feed_for(eng, "focusing", 3)
    assert not eng.paused, "복귀 시 재시작"

    # 8) 리포트 요약 합치성
    assert len(eng.warnings) == 3, f"누적 경고 3건 (휴대폰 2 + 졸음 1): {len(eng.warnings)}"
    s = eng.summary()
    assert abs(s["elapsed"] - (
        s["state_seconds"]["focusing"] + s["state_seconds"]["drowsy"]
        + s["state_seconds"]["phone"] + s["state_seconds"]["absent"])) < 1.0
    assert 0.0 <= s["focus_ratio"] <= 1.0
    print("요약:", {k: (round(v, 1) if isinstance(v, float) else v)
               for k, v in s.items() if k not in ("warnings", "state_seconds")})

    # 9) 다수결: 6/4 → 유지, 9/1 → 전환
    eng2 = DecisionEngine()
    eng2.start(T)
    t = T
    for _ in range(10):
        eng2.feed("focusing", 0.9, t); t += 0.1
    for _ in range(4):   # window: focusing 6 + drowsy 4 → 유지
        eng2.feed("drowsy", 0.9, t); t += 0.1
    assert eng2.state == "focusing"
    for _ in range(5):   # window: focusing 1 + drowsy 9 → 전환
        eng2.feed("drowsy", 0.9, t); t += 0.1
    assert eng2.state == "drowsy"

    print("fmt_time:", fmt_time(3661))
    assert fmt_time(3661) == "01:01:01"
    print("\n✅ 판정 엔진 스모크 테스트 통과")


if __name__ == "__main__":
    main()
