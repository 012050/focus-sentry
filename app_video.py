"""focus-sentry 비디오 평가 모드 — 녹화 영상으로 판정·리포트 확인.

카메라 없이 파이프라인 테스트/데모/성능 평가에 사용.
실행: streamlit run app_video.py
"""
import tempfile
import time
from pathlib import Path

import streamlit as st

from config import ASSET_DIR, MODEL_DIR
from inference import Inference
from report import (focus_pie_fig, state_bar_fig, timeline_fig,
                    warnings_table)
from decision import fmt_time
from video_eval import evaluate_video_with_progress

st.set_page_config(page_title="focus-sentry (비디오 평가)",
                   page_icon="🎬", layout="wide")

st.title("🎬 focus-sentry — 비디오 평가")
st.caption("녹화 영상을 판정 파이프라인(모델 → 다수결 → 지속시간 규칙)으로 "
           "처리해 리포트를 생성합니다. 카메라 없는 환경에서 테스트·데모에 유용합니다.")

MODEL_PATH = st.sidebar.text_input(
    "모델 파일", value="models/best.pt")
st.sidebar.caption(f"모델 디렉터리: {MODEL_DIR}")


@st.cache_resource
def load_inference(path: str) -> Inference:
    return Inference(path)


uploaded = st.file_uploader(
    "평가할 영상 (mp4)", type=["mp4", "mov", "avi"],
    help="scripts/capture.py로 촬영한 원본 영상을 그대로 사용 가능합니다")

if st.button("▶️ 평가 시작", disabled=uploaded is None,
             use_container_width=True):
    # 업로드된 파일을 임시 경로로 저장
    tmp = Path(tempfile.gettempdir()) / f"fs_eval_{int(time.time())}.mp4"
    tmp.write_bytes(uploaded.getvalue())

    inf = load_inference(MODEL_PATH)
    bar = st.progress(0.0, text="처리 중 ...")

    def progress(done, total):
        bar.progress(min(done / total, 1.0),
                     text=f"처리 중 {done}/{total} 프레임")

    st.session_state.eval_result = evaluate_video_with_progress(
        str(tmp), inf, progress=progress)
    tmp.unlink(missing_ok=True)

res = st.session_state.get("eval_result")
if res:
    s = res["summary"]
    st.success("📊 평가 완료")

    r1, r2, r3, r4 = st.columns(4)
    r1.metric("총 시간", fmt_time(s["elapsed"]))
    r2.metric("순수 집중 시간", fmt_time(s["focus_seconds"]))
    r3.metric("집중 비율", f"{s['focus_ratio']:.0%}")
    r4.metric("처리 속도", f"{res['proc_fps']:.1f} FPS "
                          f"({res['proc_fps'] / res['video_fps']:.0f}배속)")

    st.pyplot(timeline_fig(res["timeline"], res["video_duration"]))

    f1, f2 = st.columns(2)
    with f1:
        st.pyplot(state_bar_fig(s))
    with f2:
        st.pyplot(focus_pie_fig(s))

    wt = warnings_table(s)
    st.subheader("경고 기록")
    if wt:
        st.dataframe(wt, hide_index=True)
        if (ASSET_DIR / "warning.wav").exists():
            st.audio(str(ASSET_DIR / "warning.wav"))
    else:
        st.info("경고가 발생하지 않았습니다 👏")
