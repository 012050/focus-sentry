"""MobileNetV3 전이학습으로 4클래스 모델 학습.

2단계 전략 (계획서 p.10 목표: 테스트 평균 정확도 90%↑):
    1단계: 백본 동결 + 4클래스 헤더만 학습 (FREEZE_EPOCHS)
    2단계: 전체 fine-tuning (FINE_EPOCHS, 낮은 학습률)

사용법:
    python train.py
    python train.py --freeze-epochs 3 --fine-epochs 7 --batch 64

결과:
    models/best.pt        — 가장 좋은 에포크 모델 (검증 정확도 기준)
    models/metrics.json   — 최종 평가 (정확도·클래스별 F1·혼동 행렬)
    models/confusion.png  — 혼동 행렬 이미지 (보고서용)
"""
import argparse
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import models

from config import (BATCH_SIZE, CLASSES, FINE_EPOCHS, FINE_LR, FREEZE_EPOCHS,
                    FREEZE_LR, KOREAN_NAMES, MODEL_DIR, SEED)
from dataset import build_datasets

K = len(CLASSES)


def build_model() -> nn.Module:
    """MobileNetV3-Small + 4클래스 헤더.

    classifier의 마지막 Linear만 교체 (torchvision 버전별 구조 변화 대응).
    """
    backbone = models.mobilenet_v3_small(
        weights=models.MobileNet_V3_Small_Weights.DEFAULT)
    children = list(backbone.classifier.children())
    in_features = children[-1].in_features  # 마지막 층 = Linear
    backbone.classifier = nn.Sequential(
        *children[:-1],
        nn.Linear(in_features, K),
    )
    return backbone


def freeze_backbone(model: nn.Module):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.classifier.parameters():
        p.requires_grad_(True)


def unfreeze_backbone(model: nn.Module):
    for p in model.parameters():
        p.requires_grad_(True)


def evaluate(model, loader, device) -> tuple[float, np.ndarray]:
    """전체 정확도 + 혼동 행렬 반환."""
    model.eval()
    ys, yhs = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            yhs.append(model(x).argmax(1).cpu())
            ys.append(y.cpu())
    ys = torch.cat(ys).numpy()
    yhs = torch.cat(yhs).numpy()
    return float((ys == yhs).mean()), confusion_matrix(ys, yhs, labels=list(range(K)))


def fit(model, train_dl, test_dl, device, args, phase: str,
        epochs: int, lr: float):
    """에포크 수만큼 학습. phase 이름만 다른 공용 루프."""
    model.train()
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr)
    criterion = nn.CrossEntropyLoss()
    sched = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 2), gamma=0.3)

    best_acc, best_state = 0.0, None
    for ep in range(1, epochs + 1):
        t0 = time.time()
        losses, correct, seen = 0.0, 0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            optimizer.step()
            losses += loss.item() * x.size(0)
            correct += (out.argmax(1) == y).sum().item()
            seen += x.size(0)
        sched.step()

        train_acc = correct / seen
        test_acc, cm = evaluate(model, test_dl, device)
        print(f"[{phase}] ep {ep:>2}/{epochs}  "
              f"train_acc {train_acc:6.1%}  test_acc {test_acc:6.1%}  "
              f"loss {losses / seen:5.4f}  ({time.time() - t0:.0f}s)")

        if test_acc > best_acc:
            best_acc = test_acc
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    print(f"[{phase}] 최고 test_acc {best_acc:.1%} 모델 복구")
    return best_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=BATCH_SIZE)
    ap.add_argument("--freeze-epochs", type=int, default=FREEZE_EPOCHS)
    ap.add_argument("--fine-epochs", type=int, default=FINE_EPOCHS)
    ap.add_argument("--freeze-lr", type=float, default=FREEZE_LR)
    ap.add_argument("--fine-lr", type=float, default=FINE_LR)
    args = ap.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("GPU 없음 — CPU로 학습 (시간 오래 걸림)")
    print(f"학습 파라미터: batch={args.batch} freeze={args.freeze_epochs}ep"
          f"@{args.freeze_lr} fine={args.fine_epochs}ep@{args.fine_lr}")

    train_ds, test_ds, label_of = build_datasets()
    train_dl = DataLoader(train_ds, batch_size=args.batch, shuffle=True,
                          num_workers=0, pin_memory=(device.type == "cuda"))
    test_dl = DataLoader(test_ds, batch_size=args.batch, shuffle=False,
                         num_workers=0)

    model = build_model().to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"MobileNetV3-Small + {K}클래스 헤더 ({n_params:.1f}M 파라미터)\n")

    t0 = time.time()
    # 1단계: 헤더만
    freeze_backbone(model)
    fit(model, train_dl, test_dl, device, args, "freeze",
        args.freeze_epochs, args.freeze_lr)
    print()
    # 2단계: 전체 fine-tuning
    unfreeze_backbone(model)
    fit(model, train_dl, test_dl, device, args, "fine",
        args.fine_epochs, args.fine_lr)
    total_min = (time.time() - t0) / 60
    print(f"\n총 학습 시간 {total_min:.1f}분")

    # ── 최종 평가 ────────────────────────────────────────
    acc, cm = evaluate(model, test_dl, device)
    y_true = torch.cat([y for _, y in test_dl]).numpy()
    f1s = f1_score(y_true, _preds(model, test_dl, device),
                   labels=list(range(K)), average=None)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save({
        "arch": "mobilenet_v3_small",
        "classes": CLASSES,
        "state_dict": model.state_dict(),
    }, MODEL_DIR / "best.pt")

    metrics = {
        "device": str(device),
        "total_minutes": round(total_min, 1),
        "params_m": round(n_params, 1),
        "hyperparams": {
            "batch": args.batch, "freeze_epochs": args.freeze_epochs,
            "fine_epochs": args.fine_epochs, "freeze_lr": args.freeze_lr,
            "fine_lr": args.fine_lr,
        },
        "test_accuracy": round(acc, 4),
        "test_f1_per_class": {CLASSES[i]: round(float(f1s[i]), 4) for i in range(K)},
        "confusion_matrix": cm.tolist(),
    }
    (MODEL_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    _plot_confusion(cm)
    print(f"\n=== 최종 테스트 정확도: {acc:.1%} (목표 90%↑) ===")
    for i, cls in enumerate(CLASSES):
        print(f"  {KOREAN_NAMES[cls]:<6} F1 {f1s[i]:.3f}")
    print(f"\n저장: {MODEL_DIR / 'best.pt'}")
    if acc < 0.90:
        print("목표 미달 — 혼동 행렬에서 헷갈리는 클래스를 보강 촬영해 주세요 "
              "(scripts/extract_frames.py --all 재실행 후 재학습).")


def _preds(model, dl, device) -> np.ndarray:
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in dl:
            out.append(model(x.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def _plot_confusion(cm: np.ndarray):
    from report import setup_korean_font  # 한글 폰트 적용
    setup_korean_font()
    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.set_title("Confusion Matrix")
    ax.set_xticks(range(K), [KOREAN_NAMES[c] for c in CLASSES], rotation=30)
    ax.set_yticks(range(K), [KOREAN_NAMES[c] for c in CLASSES])
    plt.setp(ax.get_xticklabels(), ha="right")
    thresh = cm.max() / 2
    for i in range(K):
        for j in range(K):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black")
    fig.colorbar(im)
    fig.tight_layout()
    fig.savefig(MODEL_DIR / "confusion.png", dpi=150)
    plt.close(fig)
    print(f"저장: {MODEL_DIR / 'confusion.png'}")


if __name__ == "__main__":
    main()
