# scripts/p4_predict.py
#
# [Final Project] 처음 보는 영상의 키포인트로 동작 예측 + Unity 데모용 파일 저장
#   제공 코드에서 바꾼 점
#   1) 최종 모델(1D CNN, checkpoints/best_cnn.pth) 사용 (--model mlp 로 베이스라인)
#   2) 입력 키포인트에 학습과 같은 후처리(p1_2: 이상치 보간 + 5프레임 이동 평균)를 적용
#   3) 영상 전체 예측(모든 윈도우 확률 평균, 제공 코드와 같음)에 더해,
#      게임처럼 "지금 이 순간"의 예측을 프레임마다 계산
#        - 프레임 t에서 끝나는 30프레임 윈도우의 확률 (t ≥ 29)
#        - 최근 SMOOTH_FRAMES 프레임의 확률 평균
#        - 평균 확신도가 SWITCH_CONF 이상일 때만 표시 종목(=배경)을 바꿈 → 순간적인 오답으로 배경이 깜빡이지 않게
#   4) Unity용 키포인트 CSV와 프레임별 예측 CSV를 results/demo/에 저장
#
# 사용법
#   python scripts/p4_predict.py --input data/test_keypoints/Curling/Curling_test_01.npz
#   python scripts/p4_predict.py --all-test          # 테스트 영상 16개 전부
#   python scripts/p4_predict.py --input ... --view  # Viser로 재생 (제공 코드와 같은 화면)

from pathlib import Path
import sys
import json
import glob
import argparse

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from p1_2_post_processing import process as postprocess

LABEL_PATH = ROOT / "data" / "dataset" / "labels.json"
DEMO_DIR = ROOT / "results" / "demo"
SEQ_LENGTH = 30
STRIDE = 15
SMOOTH_FRAMES = 15      # 약 0.5초
SWITCH_CONF = 0.5


def load_model(kind, num_classes):
    if kind == "cnn":
        from p3_train_cnn import ActionCNN, CKPT_NAME
        model, ckpt = ActionCNN(num_classes=num_classes), ROOT / "checkpoints" / CKPT_NAME
    else:
        from p3_train_mlp import ActionMLP
        model, ckpt = ActionMLP(num_classes=num_classes), ROOT / "checkpoints" / "best_mlp.pth"
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    return model.eval()


def load_motion(path):
    """npz(p1 결과) → 후처리 적용, npy(p1_2 결과) → 그대로. 반환 (T, 33, 3)"""
    path = Path(path)
    if path.suffix == ".npz":
        motion, _ = postprocess(str(path))
        return motion
    return np.load(path).astype(np.float32)


def predict(model, motion):
    T = len(motion)
    if T < SEQ_LENGTH:
        raise ValueError("Video is shorter than 30 detected frames.")
    flat = motion.reshape(T, 99)
    # 프레임마다 끝나는 윈도우 (stride 1): 게임 화면용
    X_all = np.stack([flat[t - SEQ_LENGTH + 1:t + 1] for t in range(SEQ_LENGTH - 1, T)]).astype(np.float32)
    with torch.no_grad():
        p_all = torch.softmax(model(torch.from_numpy(X_all)), 1).numpy()
    # 제공 코드와 같은 영상 단위 예측: stride 15 윈도우 확률 평균
    starts = list(range(0, T - SEQ_LENGTH + 1, STRIDE))
    p_video = p_all[starts].mean(0)
    return p_all, p_video


def frame_timeline(p_all, names, T):
    """프레임별 표시 종목: 최근 확률 평균 + 확신도 기준 전환"""
    rows, shown = [], None
    for t in range(T):
        if t < SEQ_LENGTH - 1:
            rows.append(dict(frame=t, shown="", shown_conf=0.0, top="", top_conf=0.0))
            continue
        i = t - (SEQ_LENGTH - 1)
        p = p_all[max(0, i - SMOOTH_FRAMES + 1):i + 1].mean(0)
        top = int(p.argmax())
        if shown is None or (top != shown and p[top] >= SWITCH_CONF):
            shown = top
        rows.append(dict(frame=t, shown=names[shown], shown_conf=round(float(p[shown]), 3),
                         top=names[top], top_conf=round(float(p[top]), 3)))
    return pd.DataFrame(rows)


def export_unity_csv(motion, output_path):
    """motion (T, 33, 3) → Unity CSV (frame, landmark, x, y, z, visibility)"""
    T = len(motion)
    df = pd.DataFrame({
        "frame": np.repeat(np.arange(T), 33),
        "landmark": np.tile(np.arange(33), T),
        "x": motion[..., 0].ravel(), "y": motion[..., 1].ravel(), "z": motion[..., 2].ravel(),
        "visibility": 1.0,
    })
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False, float_format="%.5f")


def run(path, model, names, true_label=None, view=False):
    motion = load_motion(path)
    p_all, p_video = predict(model, motion)
    pred = names[int(p_video.argmax())]
    name = Path(path).stem
    print(f"\nInput: {name}  Frames: {len(motion)}")
    for i in np.argsort(-p_video)[:3]:
        print(f"  {names[i]:22s} {p_video[i]:.3f}")
    print(f"Predicted action: {pred}" + (f"   (정답: {true_label})" if true_label else ""))

    tl = frame_timeline(p_all, names, len(motion))
    tl["true"] = true_label or ""
    export_unity_csv(motion, DEMO_DIR / f"{name}_motion.csv")
    tl.to_csv(DEMO_DIR / f"{name}_pred.csv", index=False)

    if view:
        from utils.viser_test import PoseViser
        vis = PoseViser(fps=30)
        vis.server.gui.add_text("Predicted Action", initial_value=pred, disabled=True)
        vis.server.gui.add_number("Confidence", initial_value=float(p_video.max()), disabled=True)
        vis.play_sequence(motion)
    return dict(video=name, true=true_label, pred=pred, confidence=round(float(p_video.max()), 3))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="키포인트 파일 (.npz: p1 결과, .npy: p1_2 결과)")
    ap.add_argument("--all-test", action="store_true", help="data/test_keypoints의 모든 영상")
    ap.add_argument("--model", default="cnn", choices=["cnn", "mlp"])
    ap.add_argument("--view", action="store_true", help="Viser로 재생")
    args = ap.parse_args()

    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    names = [k for k, _ in sorted(labels.items(), key=lambda kv: kv[1])]
    model = load_model(args.model, len(names))

    if args.all_test:
        paths = sorted(glob.glob(str(ROOT / "data" / "test_keypoints" / "*" / "*.npz")))
        rows = [run(p, model, names, Path(p).parent.name) for p in paths]
        df = pd.DataFrame(rows)
        df.to_csv(DEMO_DIR / f"summary_{args.model}.csv", index=False)
        print(f"\n영상 단위 정확도: {(df.true == df.pred).mean():.3f}  → {DEMO_DIR}")
    elif args.input:
        p = Path(args.input)
        p = p if p.is_absolute() else ROOT / p
        run(p, model, names, view=args.view)
    else:
        ap.error("--input 또는 --all-test 를 지정하세요")


if __name__ == "__main__":
    main()
