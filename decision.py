"""상태 판정 엔진 (계획서 p.6 흐름도).

프레임마다 (label, confidence, now)를 feed() 하면:
    1. 최고 확률 ≥ CONF_THRESHOLD(0.8) 일 때만 판정 후보
    2. 최근 VOTE_WINDOW(10)프레임 다수결로 현재 상태 확정
    3. 상태별 지속 시간 누적 → 규칙 발동
         - 졸음 10초↑  → 경고 이벤트
         - 휴대폰 10초↑ → 경고 + 사용 횟수 +1
         - 자리비움 60초↑ → 타이머 자동 일시정지 (다른 상태로 복귀 시 재시작)

순수 집중 시간·비율·상태별 시간 등 리포트 데이터를 이 곳에서 관리.
"""
from __future__ import annotations

import time
from collections import Counter, deque
from dataclasses import dataclass, field

from config import (ABSENT_PAUSE_SECONDS, CONF_THRESHOLD, DROWSY_WARN_SECONDS,
                    KOREAN_NAMES, PHONE_WARN_SECONDS, VOTE_WINDOW)


@dataclass
class Warning:
    t: float          # wall clock (time.time())
    kind: str         # "drowsy" | "phone"
    message: str


@dataclass
class DecisionEngine:
    threshold: float = CONF_THRESHOLD
    vote_window: int = VOTE_WINDOW

    votes: deque = field(default_factory=lambda: deque(maxlen=VOTE_WINDOW))
    state: str = "focusing"     # 초기 상태 (시작 전 화면)
    state_since: float = field(default_factory=time.time)

    # 누적 기록
    state_seconds: dict = field(default_factory=lambda: {"focusing": 0.0,
                                                         "drowsy": 0.0,
                                                         "phone": 0.0,
                                                         "absent": 0.0})
    focus_seconds: float = 0.0
    paused_seconds: float = 0.0
    phone_count: int = 0
    warnings: list[Warning] = field(default_factory=list)
    paused: bool = False
    started: bool = False
    timeline: list = field(default_factory=list)  # (시각, 상태) 변경 이력

    _last_t: float = 0.0
    _warned_in_episode: set = field(default_factory=set)
    _paused_at: float = 0.0

    # ── 판정 ─────────────────────────────────────────────
    def feed(self, label: str, conf: float, now: float | None = None):
        """하나의 프레임 판정 결과를 반영. 리턴: 새로 발생한 경고 list."""
        now = time.time() if now is None else now  # 0.0도 유효 (영상 시간)
        dt = now - self._last_t if self._last_t else 0.0
        self._last_t = now
        if dt < 0:
            dt = 0.0

        new_warnings: list[Warning] = []

        if self.started:
            # 이전 상태 시간 누적
            self.state_seconds[self.state] += dt
            if self.state == "focusing" and not self.paused:
                self.focus_seconds += dt
            if self.paused:
                self.paused_seconds += dt

        if conf >= self.threshold:
            self.votes.append(label)
            voted = self._majority()
            if voted is not None and voted != self.state:
                self._change_state(voted, now, new_warnings)

        # 현재 상태 지속 시간 규칙 검사
        dur = now - self.state_since
        if self.state == "drowsy" and dur >= DROWSY_WARN_SECONDS \
                and "drowsy" not in self._warned_in_episode:
            self._warned_in_episode.add("drowsy")
            new_warnings.append(Warning(now, "drowsy",
                                        f"졸음 {dur:.0f}초 — 잠시 일어나 스트레칭하세요"))
        elif self.state == "phone" and dur >= PHONE_WARN_SECONDS \
                and "phone" not in self._warned_in_episode:
            self._warned_in_episode.add("phone")
            self.phone_count += 1
            new_warnings.append(Warning(now, "phone",
                                        f"휴대폰 사용 {dur:.0f}초 — 책을 보자"))
        if self.state == "absent" and not self.paused \
                and dur >= ABSENT_PAUSE_SECONDS:
            self._paused_at = now
            self.paused = True

        self.warnings.extend(new_warnings)
        return new_warnings

    def _majority(self) -> str | None:
        if len(self.votes) < 3:   # 샘플 부족 시 판정 유보 (안정성)
            return None
        c = Counter(self.votes)
        top = c.most_common()
        best, best_n = top[0]
        # 동점 시 기존 상태 유지 (깜빡임 방지)
        if sum(1 for _, n in top if n == best_n) > 1 and best == self.state:
            return self.state
        if best == self.state:
            return self.state
        # 동점이지만 기존 상태가 아닌 경우 → 가장 최근 등장한 후보
        if sum(1 for _, n in top if n == best_n) > 1:
            for label in reversed(list(self.votes)):
                if c[label] == best_n:
                    return label
        return best

    def _change_state(self, new_state: str, now: float,
                      new_warnings: list[Warning]):
        self.state = new_state
        self.state_since = now
        self.timeline.append((now, new_state))
        self._warned_in_episode.discard(new_state)
        if new_state != "absent" and self.paused:
            # 복귀 → 타이머 재시작 (paused_seconds는 feed()에서 프레임마다 누적)
            self.paused = False

    # ── 세션 관리 ─────────────────────────────────────────
    def start(self, now: float | None = None):
        now = time.time() if now is None else now
        self.reset()
        self.started = True
        self._last_t = now
        self.state_since = now
        self.timeline = [(now, self.state)]

    def reset(self):
        self.votes.clear()
        self.state = "focusing"
        self.state_since = time.time()
        self.timeline = []
        self.state_seconds = {"focusing": 0.0, "drowsy": 0.0,
                              "phone": 0.0, "absent": 0.0}
        self.focus_seconds = 0.0
        self.paused_seconds = 0.0
        self.phone_count = 0
        self.warnings = []
        self.paused = False
        self._last_t = 0.0
        self._warned_in_episode = set()
        self._paused_at = 0.0

    # ── 리포트 ────────────────────────────────────────────
    @property
    def elapsed(self) -> float:
        if not self.started:
            return 0.0
        return self.focus_seconds + (
            self.state_seconds["drowsy"] + self.state_seconds["phone"]
            + self.state_seconds["absent"])

    @property
    def focus_ratio(self) -> float:
        e = self.elapsed
        return self.focus_seconds / e if e > 0 else 0.0

    def summary(self) -> dict:
        return {
            "elapsed": self.elapsed,
            "focus_seconds": self.focus_seconds,
            "focus_ratio": self.focus_ratio,
            "paused_seconds": self.paused_seconds,
            "phone_count": self.phone_count,
            "warning_count": len(self.warnings),
            "state_seconds": dict(self.state_seconds),
            "warnings": [(w.t, w.kind, w.message) for w in self.warnings],
        }


def fmt_time(sec: float) -> str:
    """초 → HH:MM:SS"""
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"
