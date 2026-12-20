# scripts/p3_train_cnn.py
#
# [Final Project] 시간축 1D CNN 학습 (E3에서 추가한 모델)
#   입력: (B, 30, 99) = 30프레임 × (33관절 × x,y,z)
#   구조: Conv1d(99→64, k=5) → BN → ReLU → Conv1d(64→64, k=5) → BN → ReLU
#         → 시간축 평균 풀링 → Linear(64→클래스 수)
#   학습: Adam lr 0.001, batch 16, 30 epoch, seed 42, 회전·좌우 반전 증강(augment.py)
#   마지막 epoch의 모델을 저장 (검증 점수로 epoch를 고르지 않음, 실험의 평가 방식과 같음)

from pathlib import Path
import sys
import json

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from augment import rotate_mirror

DATA_DIR = ROOT / "data" / "dataset"
MODEL_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"
CKPT_NAME = "best_cnn.pth"

BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 0.001
SEED = 42


class ActionCNN(nn.Module):
    def __init__(self, n_features=99, num_classes=8, channels=64, kernel=5):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding=kernel // 2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2),
            nn.BatchNorm1d(channels),
            nn.ReLU(),
        )
        self.fc = nn.Linear(channels, num_classes)

    def forward(self, x):                  # x: (B, T, F)
        h = self.conv(x.transpose(1, 2))   # (B, C, T)
        return self.fc(h.mean(dim=2))      # 시간축 평균 → (B, num_classes)


def build_model(num_classes):
    return ActionCNN(num_classes=num_classes)


def main():
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    X_train = torch.from_numpy(np.load(DATA_DIR / "X_train.npy"))
    y_train = torch.from_numpy(np.load(DATA_DIR / "y_train.npy"))
    X_val = torch.from_numpy(np.load(DATA_DIR / "X_val.npy"))
    y_val = torch.from_numpy(np.load(DATA_DIR / "y_val.npy"))
    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        num_classes = len(json.load(f))

    model = build_model(num_classes)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    log = []
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(y_train), generator=gen)
        tl = tc = 0
        for i in range(0, len(perm), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            xb = rotate_mirror(X_train[b], gen)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, y_train[b])
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
            tc += (out.argmax(1) == y_train[b]).sum().item()
        model.eval()
        with torch.no_grad():
            o = model(X_val)
            vl = loss_fn(o, y_val).item()
            va = (o.argmax(1) == y_val).float().mean().item()
        log.append(dict(epoch=epoch + 1, train_loss=tl / len(y_train), train_acc=tc / len(y_train),
                        val_loss=vl, val_acc=va))
        print(f"Epoch {epoch + 1:02d}/{EPOCHS} | Train Loss: {tl / len(y_train):.4f} | "
              f"Train Acc: {tc / len(y_train):.3f} | Val Loss: {vl:.4f} | Val Acc: {va:.3f}")

    MODEL_DIR.mkdir(exist_ok=True)
    RESULT_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / CKPT_NAME)
    pd.DataFrame(log).to_csv(RESULT_DIR / "train_log_cnn.csv", index=False)
    print(f"\nSaved → {MODEL_DIR / CKPT_NAME} (last epoch)")


if __name__ == "__main__":
    main()
