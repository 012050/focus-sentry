"""중간계획서 pptx — TensorFlow/Keras → PyTorch 전환 텍스트 수정.

python scripts/update_plan_pptx.py
"""
import shutil
import sys
from pathlib import Path

from pptx import Presentation

PPTX = Path(r"C:\com\synologyDrive\obsidian\학교\3학년 2학기\임베디드시스템및실습"
            r"\팀프로젝트\중간계획서\임베디드_기말프로젝트_중간계획서_류재경_최범준.pptx")

# (구문자열, 신문자열) — 부분 문자열 교체
REPLACEMENTS = [
    ("구글 Teachable Machine을 이용한", "PyTorch 전이학습을 이용한"),
    ("구글 Teachable Machine, TensorFlow/Keras, OpenCV, Streamlit, Google Colab",
     "PyTorch/torchvision (GPU), OpenCV, Streamlit, streamlit-webrtc"),
    ("Teachable Machine 웹캠 '길게 눌러 녹화'로 연속 촬영 → 클래스당 30~60초면 수백 장",
     "OpenCV 촬영 스크립트로 연속 촬영 (클래스당 45초씩 반복)"),
    ("Teachable Machine", "PyTorch (GPU)"),
    ("Keras(.h5) 모델", "PyTorch(.pt) 모델"),
    ("(Teachable Machine 입력 형식)", "(MobileNetV3 입력 형식)"),
]

done = 0


def iter_shapes(shapes):
    for sh in shapes:
        if sh.shape_type == 6:  # GROUP
            yield from iter_shapes(sh.shapes)
        else:
            yield sh


def replace_in_paragraph(para, old: str, new: str) -> bool:
    """단일 run 안에 old가 있으면 run만 교체, 아니면 para 전체 교체."""
    # 1) run 수준
    for run in para.runs:
        if old in run.text:
            run.text = run.text.replace(old, new)
            return True
    # 2) para 수준 (run 경계 걸침) — 첫 run에 전체 텍스트, 나머지 비우기
    full = "".join(r.text for r in para.runs)
    if old in full:
        if para.runs:
            para.runs[0].text = full.replace(old, new)
            for r in para.runs[1:]:
                r.text = ""
        return True
    return False


def main():
    global done
    if not PPTX.exists():
        raise SystemExit(f"파일을 찾을 수 없음: {PPTX}")

    backup = PPTX.with_name(PPTX.stem + "_원본.bak.pptx")
    if not backup.exists():
        shutil.copy2(PPTX, backup)
        print(f"백업: {backup.name}")

    prs = Presentation(str(PPTX))
    for i, slide in enumerate(prs.slides, 1):
        for sh in iter_shapes(slide.shapes):
            tf = sh.text_frame if sh.has_text_frame else None
            if tf is None:
                continue
            for para in tf.paragraphs:
                for old, new in REPLACEMENTS:
                    if replace_in_paragraph(para, old, new):
                        done += 1
                        print(f"  slide {i}: {old[:40]!r} → {new[:40]!r}")
            # 테이블도 점검
            if getattr(sh, "has_table", False):
                for row in sh.table.rows:
                    for cell in row.cells:
                        for para in cell.text_frame.paragraphs:
                            for old, new in REPLACEMENTS:
                                if replace_in_paragraph(para, old, new):
                                    done += 1
                                    print(f"  slide {i} [table]: {old[:40]!r} → {new[:40]!r}")

    prs.save(str(PPTX))
    print(f"\n완료: {done}곳 수정 저장 → {PPTX.name}")

    # 검증: 남은 참고 문자열 점검
    prs2 = Presentation(str(PPTX))
    leftovers = []
    for i, slide in enumerate(prs2.slides, 1):
        for sh in iter_shapes(slide.shapes):
            if sh.has_text_frame:
                t = sh.text_frame.text
                for kw in ("Teachable Machine", "TensorFlow", "Keras", "Colab"):
                    if kw in t:
                        leftovers.append(f"slide {i}: {kw}")
    if leftovers:
        print("!! 남은 참조:")
        for l in leftovers:
            print("  ", l)
    else:
        print("검증: Teachable Machine/TensorFlow/Keras/Colab 참조 없음")


if __name__ == "__main__":
    main()
