# scripts/evaluate.py
#
# [Final Project] 검증(또는 테스트) 결과 정리
#   - 윈도우 단위 정확도, 영상 단위 정확도(영상의 윈도우 확률 평균 → 가장 높은 클래스)
#   - 클래스별 정확도, 혼동 행렬 그림, 영상별 예측표
#
# 사용법
#   python scripts/evaluate.py                          # 베이스라인 MLP, 검증 데이터
#   python scripts/evaluate.py --model cnn              # 최종 모델 (p3_train_cnn.py에서 정의, 있을 때)
#   python scripts/evaluate.py --split test             # 테스트 영상 (data/processed_test)

from pathlib import Path
import sys
import json
import argparse

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
DATA_DIR = ROOT / "data" / "dataset"
RESULT_DIR = ROOT / "results"
SEQ_LENGTH, STRIDE = 30, 15


def load_model(kind, num_classes):
    if kind == "mlp":
        from p3_train_mlp import ActionMLP
        model = ActionMLP(num_classes=num_classes)
        ckpt = ROOT / "checkpoints" / "best_mlp.pth"
    else:
        from p3_train_cnn import build_model, CKPT_NAME
        model = build_model(num_classes)
        ckpt = ROOT / "checkpoints" / CKPT_NAME
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.eval()


def test_windows(labels):
    """data/processed_test/<클래스>/<이름>.npy → 윈도우, 라벨, 영상 이름"""
    X, y, vid = [], [], []
    for d in sorted((ROOT / "data" / "processed_test").iterdir()):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.npy")):
            m = np.load(p)
            for s in range(0, len(m) - SEQ_LENGTH + 1, STRIDE):
                X.append(m[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99))
                y.append(labels[d.name])
                vid.append(p.stem)
    return np.asarray(X, np.float32), np.asarray(y), np.asarray(vid)


def confusion(y_true, y_pred, n):
    cm = np.zeros((n, n), int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def plot_cm(cm, names, title, path):
    rate = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
    short = [n.replace("_", "\n") for n in names]
    ax.set_xticks(range(len(names)), short, fontsize=7)
    ax.set_yticks(range(len(names)), short, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    for i in range(len(names)):
        for j in range(len(names)):
            if cm[i, j]:
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if rate[i, j] > 0.5 else "black")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp", choices=["mlp", "cnn"])
    ap.add_argument("--split", default="val", choices=["val", "test"])
    args = ap.parse_args()

    with open(DATA_DIR / "labels.json", encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    n = len(names)

    if args.split == "val":
        X = np.load(DATA_DIR / "X_val.npy")
        y = np.load(DATA_DIR / "y_val.npy")
        vid = np.load(DATA_DIR / "vid_val.npy")
    else:
        X, y, vid = test_windows(labels)

    model = load_model(args.model, n)
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()
    pred = prob.argmax(1)

    # 영상 단위: 영상의 모든 윈도우 확률 평균 (제공 p4와 같은 방식)
    rows = []
    for v in dict.fromkeys(vid):
        m = vid == v
        p = prob[m].mean(0)
        rows.append(dict(video=v, true=names[y[m][0]], pred=names[p.argmax()],
                         confidence=round(float(p.max()), 3), windows=int(m.sum()),
                         window_acc=round(float((pred[m] == y[m]).mean()), 3)))
    vdf = pd.DataFrame(rows)

    tag = f"{args.model}_{args.split}"
    cm_w = confusion(y, pred, n)
    cm_v = confusion([labels[t] for t in vdf.true], [labels[p] for p in vdf.pred], n)
    win_acc = float((pred == y).mean())
    vid_acc = float((vdf.true == vdf.pred).mean())
    per_class = {names[i]: round(float(cm_w[i, i] / max(cm_w[i].sum(), 1)), 3) for i in range(n)}

    RESULT_DIR.mkdir(exist_ok=True)
    plot_cm(cm_w, names, f"{args.model.upper()} {args.split}: windows (acc {win_acc:.3f})",
            RESULT_DIR / f"confusion_{tag}_windows.png")
    plot_cm(cm_v, names, f"{args.model.upper()} {args.split}: videos (acc {vid_acc:.3f})",
            RESULT_DIR / f"confusion_{tag}_videos.png")
    vdf.to_csv(RESULT_DIR / f"predictions_{tag}.csv", index=False)
    summary = dict(model=args.model, split=args.split, windows=len(y), videos=len(vdf),
                   window_acc=round(win_acc, 3), video_acc=round(vid_acc, 3), per_class_window_acc=per_class)
    with open(RESULT_DIR / f"summary_{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(vdf.to_string(index=False))


if __name__ == "__main__":
    main()
