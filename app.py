"""focus-sentry 웹 서비스 (Streamlit + streamlit-webrtc).

실행:
    streamlit run app.py

화면:
    - 실시간 카메라 → GPU 인퍼런스 → 4상태 판정 오버레이
    - 현재 상태 / 순수 집중 시간 / 집중 비율 / FPS 라이브 표시
    - 졸음·휴대폰 10초 지속 시 경고음 + 알림
    - 자리 비움 1분 시 타이머 자동 일시정지 (복귀 시 재시작)
    - 종료 시 학습 리포트 (상태별 시간, 집중 비율, 경고 기록)
"""
import time

import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
from streamlit_webrtc import VideoTransformerBase, webrtc_streamer

from config import (ASSET_DIR, CLASSES, KOREAN_NAMES, STATE_COLORS,
                    TARGET_FPS)
from decision import DecisionEngine, Warning, fmt_time
from inference import Inference
from report import focus_pie_fig, state_bar_fig, warnings_table

st.set_page_config(page_title="focus-sentry", page_icon="🎓", layout="wide")

# ── 사이드바 (세팅) ──────────────────────────────────────
st.sidebar.title("🎓 focus-sentry")
MODEL_PATH = st.sidebar.text_input(
    "모델 파일", value="models/best.pt",
    help="train.py로 학습한 모델 경로")
st.sidebar.caption(
    "카메라: 브라우저 기본 카메라 사용\n"
    "(다중 카메라면 브라우저 권한 설정에서 변경)")
THRESHOLD = st.sidebar.slider(
    "확률 임계값", 0.50, 0.95, 0.80, 0.05,
    help="이 확률 이상일 때만 판정에 참여 (계획서: 0.8)")
st.sidebar.caption(f"목표 처리 속도: {TARGET_FPS} FPS 이상")

# ── 애플리케이션 상태 ────────────────────────────────────
if "app" not in st.session_state:
    st.session_state.app = {
        "inf": None,      # Inference
        "engine": DecisionEngine(),
        "active": False,
        "fps": 0.0,
        "last": None,     # 마지막 프레임 판정 (label, conf, t)
    }


@st.cache_resource
def load_inference(path: str) -> Inference:
    return Inference(path)


app = st.session_state.app
if app["inf"] is None:
    with st.spinner("모델 로딩 중 (GPU 워밍업 포함) ..."):
        app["inf"] = load_inference(MODEL_PATH)

# 임계값 변경 반영
app["engine"].threshold = THRESHOLD


# ── 오버레이 (PIL — 한글 지원) ────────────────────────────
_FONT = None
try:
    _FONT = ImageFont.truetype("C:/Windows/Fonts/malgunsl.ttf", 26)
    _FONT_S = ImageFont.truetype("C:/Windows/Fonts/malgunsl.ttf", 22)
except OSError:
    _FONT = ImageFont.load_default()
    _FONT_S = _FONT


def overlay(frame_bgr: np.ndarray) -> np.ndarray:
    """HUD: 상태·확률 / 집중 시간 / FPS."""
    last = app["last"]
    engine = app["engine"]
    img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    x, y, w = 16, 12, 330
    h = 88 if engine.paused else 64
    d.rounded_rectangle([x, y, x + w, y + h], radius=12, fill=(15, 23, 42, 190))

    if last is not None and app["active"]:
        label, conf, _ = last
        color = STATE_COLORS.get(label, "#ffffff")
        txt = f"● {KOREAN_NAMES.get(label, label)}  {conf:.0%}"
        d.text((x + 14, y + 10), txt, font=_FONT, fill=color)
    else:
        d.text((x + 14, y + 10), "● 대기 중", font=_FONT, fill="#94a3b8")

    focus = fmt_time(engine.focus_seconds)
    fps = f"{app['fps']:.0f}"
    d.text((x + 14, y + 42), f"집중 {focus}    {fps} FPS",
           font=_FONT_S, fill="#e2e8f0")

    if engine.paused:
        d.rounded_rectangle([0, img.height - 52, img.width, img.height],
                            radius=0, fill=(185, 28, 28, 200))
        d.text((img.width // 2 - 210, img.height - 42),
               "⏸ 일시정지 — 자리에 복귀하면 재시작",
               font=_FONT_S, fill="white")

    img = Image.alpha_composite(img.convert("RGBA"), ov)
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


# ── 비디오 프로세서 ───────────────────────────────────────
class Processor(VideoTransformerBase):
    def __init__(self):
        self._last_perf = 0.0

    def transform(self, frame: np.ndarray) -> np.ndarray:
        if not app["active"]:
            return overlay(frame)

        t0 = time.perf_counter()
        label, conf, probs = app["inf"].frame(frame)
        new_warns = app["engine"].feed(label, conf)
        app["last"] = (label, conf, t0)
        for w in new_warns:
            app.setdefault("pending_warns", []).append(w)

        now = time.perf_counter()
        dt = now - self._last_perf
        if dt > 0:
            app["fps"] = 0.9 * app["fps"] + 0.1 * (1 / dt) if app["fps"] else 1 / dt
        self._last_perf = now

        return overlay(frame)


def processor_factory() -> VideoTransformerBase:
    return Processor()


webrtc_streamer(
    video_processor_factory=processor_factory,
    key="webrtc-main",
)

# ── 컨트롤 (시작/종료) ───────────────────────────────────
st.title("🎓 공부 집중도 모니터링")
c1, c2, c3 = st.columns([1, 1, 4])
if not app["active"]:
    if c1.button("▶️ 공부 시작", use_container_width=True):
        app["engine"].start()
        app["active"] = True
        app["pending_warns"] = []
        st.session_state.pop("last_summary", None)
        st.rerun()
else:
    if c2.button("⏹️ 종료 (리포트)", use_container_width=True):
        app["active"] = False
        st.session_state.last_summary = app["engine"].summary()
        st.rerun()


# ── 라이브 대시보드 ───────────────────────────────────────
@st.fragment(run_every="1s")
def dashboard():
    if not app["active"]:
        return
    engine = app["engine"]
    last = app["last"]

    m1, m2, m3, m4 = st.columns(4)
    if last:
        label, conf, _ = last
        m1.markdown(f"**현재 상태**", unsafe_allow_html=True)
        m1.markdown(
            f"<div style='font-size:2rem;color:{STATE_COLORS.get(label)}'>"
            f"● {KOREAN_NAMES.get(label, label)} ({conf:.0%})</div>",
            unsafe_allow_html=True)
    m2.metric("순수 집중 시간", fmt_time(engine.focus_seconds))
    m3.metric("집중 비율", f"{engine.focus_ratio:.0%}")
    m4.metric("처리 속도", f"{app['fps']:.1f} FPS",
              delta=None if app["fps"] >= TARGET_FPS
              else f"목표 {TARGET_FPS} FPS")

    if engine.paused:
        st.warning("⏸️ 자리 비움 1분 — 타이머 일시정지 중")

    # 새 경고 → 알림 + 경고음
    for w in list(app.get("pending_warns", [])):
        st.error(f"🔔 [{KOREAN_NAMES.get(w.kind)}] {w.message}",
                 icon=None)
        if (ASSET_DIR / "warning.wav").exists():
            st.audio(str(ASSET_DIR / "warning.wav"))
    if app.get("pending_warns"):
        app["pending_warns"].clear()

    st.caption(
        f"최근 경고 {engine.phone_count}회(휴대폰) / "
        f"누적 {len(engine.warnings)}건 · "
        f"판정: 확률≥{engine.threshold:.2f} + 10프레임 다수결")


dashboard()

# ── 리포트 (종료 후) ─────────────────────────────────────
if st.session_state.get("last_summary") and not app["active"]:
    s = st.session_state.last_summary
    st.success("📊 학습 리포트")
    r1, r2, r3, r4 = st.columns(4)
    r1.metric("총 공부 시간", fmt_time(s["elapsed"]))
    r2.metric("순수 집중 시간", fmt_time(s["focus_seconds"]))
    r3.metric("집중 비율", f"{s['focus_ratio']:.0%}")
    r4.metric("휴대폰 사용", f"{s['phone_count']}회")

    f1, f2 = st.columns(2)
    with f1:
        st.pyplot(state_bar_fig(s))
    with f2:
        st.pyplot(focus_pie_fig(s))

    wt = warnings_table(s)
    if wt:
        st.subheader("경고 기록")
        st.dataframe(wt, hide_index=True)
    else:
        st.subheader("경고 기록")
        st.info("경고가 발생하지 않았습니다 👏")
