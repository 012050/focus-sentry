"""학습 리포트 차트 생성 (Streamlit에 st.pyplot 으로 표시).

DecisionEngine.summary() 딕셔너리 인자.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.figure import Figure

from config import KOREAN_NAMES, STATE_COLORS

def setup_korean_font() -> str | None:
    """한글 폰트(Malgun Gothic)를 matplotlib에 적용. 없으면 None."""
    for name in ("Malgun Gothic", "맑은 고딕", "Noto Sans CJK KR"):
        if any(name.lower() == f.name.lower()
               for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


setup_korean_font()

_ORDER = ["focusing", "drowsy", "phone", "absent"]


def state_bar_fig(summary: dict) -> Figure:
    """상태별 시간 막대 그래프."""
    fig, ax = plt.subplots(figsize=(6, 3.2))
    vals = [summary["state_seconds"][c] / 60 for c in _ORDER]
    colors = [STATE_COLORS[c] for c in _ORDER]
    labels = [KOREAN_NAMES[c] for c in _ORDER]
    bars = ax.bar(labels, vals, color=colors, width=0.6)
    ax.set_ylabel("시간 (분)")
    ax.set_title("상태별 시간")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.02,
                f"{v:.1f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig


def focus_pie_fig(summary: dict) -> Figure:
    """집중 비율 도넛 그래프."""
    fig, ax = plt.subplots(figsize=(4.5, 4))
    focus = summary["focus_seconds"] / 60
    other = summary["elapsed"] / 60 - focus
    ax.pie([focus, max(other, 1e-6)],
           labels=[f"집중 {summary['focus_ratio']:.0%}", f"비집중"],
           colors=[STATE_COLORS["focusing"], "#e2e8f0"],
           autopct="%1.1f%%", startangle=90,
           wedgeprops=dict(width=0.35), counterclock=False)
    ax.set_title("순수 집중 비율")
    fig.tight_layout()
    return fig


def warnings_table(summary: dict):
    """경고 기록 리스트 (app에서 표시)."""
    out = []
    for t, kind, msg in summary["warnings"]:
        out.append({"종류": KOREAN_NAMES.get(kind, kind), "시각": _hhmmss(t), "메시지": msg})
    return out


def _hhmmss(t: float) -> str:
    import datetime
    return datetime.datetime.fromtimestamp(t).strftime("%H:%M:%S")
