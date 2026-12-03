"""focus-sentry 전역 설정.

계획서(중간계획서 p.4, p.6) 기준으로 상수를 정리했다.
"""
from pathlib import Path

# ── 경로 ────────────────────────────────────────────────
ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
RAW_VIDEO_DIR = DATA_DIR / "raw" / "videos"   # 촬영 원본 영상
IMG_DIR = DATA_DIR / "processed"              # 프레임 추출 결과 (클래스별 폴더)
MODEL_DIR = ROOT / "models"
ASSET_DIR = ROOT / "assets"

# ── 클래스 정의 (폴더명 = 클래스명) ────────────────────
#   focusing : 정면, 책·노트 보며 필기
#   drowsy   : 고개 숙임, 눈 감음, 엎드림
#   phone    : 휴대폰을 들고 화면을 봄
#   absent   : 사람이 화면에 없음
CLASSES = ["focusing", "drowsy", "phone", "absent"]

KOREAN_NAMES = {
    "focusing": "집중",
    "drowsy": "졸음",
    "phone": "휴대폰",
    "absent": "자리 비움",
}

# 상태별 표시 색 (웹 화면용, hex)
STATE_COLORS = {
    "focusing": "#22c55e",  # 녹색
    "drowsy": "#f59e0b",    # 주황
    "phone": "#ef4444",     # 빨강
    "absent": "#64748b",    # 회색
}

# ── 데이터 ──────────────────────────────────────────────
IMG_SIZE = 224            # Teachable Machine 입력 형식과 동일 (224×224)
TEST_RATIO = 0.15         # 학습 85% / 테스트 15%
SEED = 42

# ── 학습 ────────────────────────────────────────────────
BATCH_SIZE = 64
FREEZE_EPOCHS = 3         # 1단계: 백본 동결, 분류 헤더만 학습
FINE_EPOCHS = 7           # 2단계: 전체 fine-tuning
FREEZE_LR = 1e-3
FINE_LR = 1e-4

# ── 상태 판정 규칙 (계획서 p.6 흐름도) ─────────────────
CONF_THRESHOLD = 0.8      # 최고 확률 ≥ 0.8 임계값
VOTE_WINDOW = 10          # 최근 10프레임 다수결
DROWSY_WARN_SECONDS = 10  # 졸음 10초 이상 지속 → 경고
PHONE_WARN_SECONDS = 10   # 휴대폰 10초 이상 지속 → 경고 + 횟수 기록
ABSENT_PAUSE_SECONDS = 60 # 자리 비움 1분 이상 → 타이머 자동 일시정지

# ── 웹 서비스 ───────────────────────────────────────────
TARGET_FPS = 5            # 성능 목표 (계획서 p.10)
