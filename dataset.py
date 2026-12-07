"""4클래스 이미지 데이터셋 (data/processed/<클래스>/ 기반).

- 85/15 train/test 분리 (시드 고정, 클래스별 균등)
- 학습: Resize 224 + 확률적 증강(수평 뒤집기/회전/밝기·대비)
- 테스트·추론: Resize 224만
- 정규화: 픽셀 [-1, 1] (Teachable Machine 입력 형식, 계획서 p.5)
"""
import random
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from config import CLASSES, IMG_SIZE, IMG_DIR, SEED, TEST_RATIO


def _transforms_train() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.25, contrast=0.25),
        transforms.RandomApply(
            [transforms.GaussianBlur(kernel_size=3)], p=0.3
        ),  # 압축·초점 아티팩트 대응
        transforms.ToTensor(),                    # [0, 1]
        transforms.Normalize([0.5] * 3, [0.5] * 3),  # → [-1, 1]
    ])


def _transforms_eval() -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.5] * 3, [0.5] * 3),
    ])


class FocusDataset(Dataset):
    def __init__(self, paths: list[Path], label_of: dict[str, int],
                 augment: bool):
        self.paths = paths
        self.label_of = label_of
        self.tf = _transforms_train() if augment else _transforms_eval()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.label_of[self.paths[i].parent.name]


def build_datasets(
    img_dir: Path = IMG_DIR,
    test_ratio: float = TEST_RATIO,
    seed: int = SEED,
) -> tuple[FocusDataset, FocusDataset, dict[str, int]]:
    """data/processed/<클래스>/*.jpg 를 수집해 (train, test, label_map) 반환."""
    label_of = {cls: i for i, cls in enumerate(CLASSES)}
    by_class: dict[str, list[Path]] = {}
    for cls in CLASSES:
        d = img_dir / cls
        files = sorted(d.glob("*.jpg")) if d.exists() else []
        if not files:
            raise SystemExit(
                f"{d} 에 이미지가 없습니다. 먼저 scripts/extract_frames.py 실행.")
        by_class[cls] = files

    rng = random.Random(seed)
    train_paths, test_paths = [], []
    for cls, files in by_class.items():
        rng.shuffle(files)
        n_test = max(1, int(len(files) * test_ratio))
        test_paths += files[:n_test]
        train_paths += files[n_test:]

    print(f"train {len(train_paths)}장 / test {len(test_paths)}장 "
          f"(시드 {seed}, test {test_ratio:.0%})")
    for cls in CLASSES:
        n_tr = sum(1 for p in train_paths if p.parent.name == cls)
        n_te = sum(1 for p in test_paths if p.parent.name == cls)
        print(f"  {cls:<10} train {n_tr:>4} / test {n_te:>4}")

    train_ds = FocusDataset(train_paths, label_of, augment=True)
    test_ds = FocusDataset(test_paths, label_of, augment=False)
    return train_ds, test_ds, label_of
