# focus-sentry 🎓

> 웹캠으로 공부 **집중 / 졸음 / 휴대폰 / 자리비움** 상태를 실시간 인식하는 웹 서비스
> — 임베디드시스템및실습 기말 프로젝트 (001반 3조: 류재경·최범준)

- **인식**: PyTorch MobileNetV3 전이학습, 4클래스 (RTX 5080 GPU)
- **판정**: 확률 임계값(0.8) + 최근 10프레임 다수결 + 지속 시간 규칙
- **경고**: 졸음·휴대폰 10초 지속 → 경고음 + 알림
- **타이머**: 자리 비움 1분 → 자동 일시정지 (복귀 시 재시작)
- **리포트**: 순수 집중 시간·비율, 상태별 시간 그래프, 휴대폰 횟수, 경고 기록
- **웹**: Streamlit + streamlit-webrtc (브라우저에서 실시간 카메라)

## 환경 구성 (Windows + NVIDIA GPU)

```powershell
py -3.15 -m venv .venv
.venv\Scripts\activate

# PyTorch (CUDA 13.0, RTX 50시리즈 대응) — 반드시 PyTorch 인덱스 사용
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130

# 나머지
pip install -r requirements.txt

# 경고음 생성 (한 번만)
python scripts/make_sound.py

# GPU 확인
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 진행 순서

### 1. 데이터 촬영 (클래스당 300~500장 목표)

```powershell
# 4가지 클래스를 각각 45초씩 촬영 (조명·각도·안경 바꿔가며 반복)
python scripts/capture.py --class focusing --seconds 45
python scripts/capture.py --class drowsy   --seconds 45
python scripts/capture.py --class phone    --seconds 45
python scripts/capture.py --class absent   --seconds 45
```

### 2. 프레임 추출 (초당 5장, 224×224)

```powershell
python scripts/extract_frames.py --all
# 클래스별 이미지 수 요약 표시 (300~500장 미만이면 보강 촬영)
```

### 3. 모델 학습

```powershell
python train.py
# 결과: models/best.pt, models/metrics.json, models/confusion.png
# 목표: 테스트 정확도 90%↑ (미달이면 혼동 행렬 기준 보강 촬영 → 재학습)
```

### 4. 웹 서비스 실행

```powershell
streamlit run app.py        # 실시간 카메라 모드 → http://localhost:8501
streamlit run app_video.py  # 비디오 평가 모드 → http://localhost:8502
```

- **app.py**: 실시간 웹캠 판정 (시작/종료, 경고음, 자동 일시정지, 리포트)
- **app_video.py**: 녹화 영상을 업로드해 판정·리포트 확인 (카메라 없는 테스트·데모용)
  - 스크립트 실행도 가능: `python video_eval.py <영상경로> [--threshold 0.8]`

### 5. 테스트

```powershell
python tests/test_decision.py      # 판정 엔진 로직 (모델 불필요)
python tests/test_perf_sim.py      # 성능표 시뮬레이션 (경고 성공률, 10분 안정성)
python tests/bench_inference.py    # GPU 인퍼런스 FPS 벤치마크
python tests/make_synthetic.py     # (선택) 파이프라인 검증용 합성 데이터
python tests/make_synthetic_video.py  # (선택) 상태 전환 합성 영상 (E2E 테스트)
```

## 폴더 구조

```
focus-sentry/
├── app.py                  # Streamlit 웹 서비스 (실시간 카메라 + 리포트)
├── app_video.py            # Streamlit 비디오 평가 (녹화 영상 판정·리포트)
├── video_eval.py           # 영상 전체 평가 코어 (app_video·스크립트 공용)
├── config.py               # 전역 설정 (클래스, 임계값, 경로)
├── dataset.py              # 4클래스 데이터셋 + 증강 + 85/15 분리
├── train.py                # MobileNetV3 2단계 학습 + 혼동 행렬
├── inference.py            # 모델 로딩 + 실시간 프레임 인퍼런스
├── decision.py             # 상태 판정 엔진 (임계값·다수결·지속시간)
├── report.py               # 리포트 차트 (상태별 시간, 집중 비율, 타임라인)
├── scripts/
│   ├── capture.py          # 웹캠 클래스별 영상 촬영
│   ├── extract_frames.py   # 영상 → 프레임 추출
│   ├── make_sound.py       # 경고음(wav) 합성
│   └── update_plan_pptx.py # (1회용) 중간계획서 pptx PyTorch 전환 수정
├── tests/
│   ├── test_decision.py    # 판정 엔진 스모크 테스트
│   ├── test_perf_sim.py    # 성능표 시뮬레이션 (경고 성공률·안정성)
│   ├── bench_inference.py  # GPU FPS 벤치마크
│   ├── make_synthetic.py   # 파이프라인 검증용 합성 데이터
│   └── make_synthetic_video.py  # 상태 전환 합성 영상 (E2E)
├── data/                   # (생성물) raw/videos + processed
├── models/                 # (생성물) best.pt, metrics.json, confusion.png
└── assets/warning.wav      # (생성물) 경고음
```

## 상태 판정 규칙 (중간계획서 p.6)

| 조건 | 동작 |
|---|---|
| 최고 확률 ≥ 0.8 | 판정 후보 (아니면 이전 상태 유지) |
| 최근 10프레임 다수결 | 현재 상태 확정 (동점 시 기존 상태 유지) |
| 졸음 10초↑ 지속 | 경고음 + 화면 알림 |
| 휴대폰 10초↑ 지속 | 경고 + 사용 횟수 +1 |
| 자리 비움 1분↑ | 타이머 자동 일시정지 → 복귀 시 재시작 |
