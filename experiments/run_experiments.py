# experiments/run_experiments.py
# 보고서 실험 표의 실험을 다시 실행해 results/experiments/에 저장
#
#   python experiments/run_experiments.py E1      # 하나만
#   python experiments/run_experiments.py         # 전부

import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
from common import (ROOT, SEEDS, cross_validate, load_videos, to_xy, raw_feature,
                    train_model, predict)
from p3_train_mlp import ActionMLP
from p3_train_cnn import ActionCNN
from augment import rotate_mirror

OUT = ROOT / "results" / "experiments"
OUT.mkdir(parents=True, exist_ok=True)


def mlp(n_classes, shape):
    return ActionMLP(input_size=int(np.prod(shape)), num_classes=n_classes)


def save(tag, res):
    pd.DataFrame(res["videos"]).to_csv(OUT / f"{tag}_videos.csv", index=False)
    np.save(OUT / f"{tag}_cm.npy", res["cm"])
    if res["curves"]:
        rows = [dict(run=i, **r) for i, h in enumerate(res["curves"]) for r in h]
        pd.DataFrame(rows).to_csv(OUT / f"{tag}_curves.csv", index=False)
    summary = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
               for k, v in res.items() if k.endswith(("mean", "std"))}
    summary["per_seed"] = [dict(seed=s["seed"], window_acc=round(s["window_acc"], 4),
                                video_acc=round(s["video_acc"], 4)) for s in res["per_seed"]]
    with open(OUT / f"{tag}_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(tag, json.dumps(summary))
    return summary


def single_split_spread():
    """E0 방식(p2의 검증 9개 + 최고 epoch 선택)을 seed만 바꿔 반복 → 점수가 얼마나 흔들리는지
    E1 당시 데이터(v1)로 p2와 같은 방식(같은 seed)으로 학습/검증을 나눈다."""
    import p2_create_dataset as p2
    vids, names = load_videos(version="v1")
    rng = np.random.default_rng(p2.SEED)
    groups = {v[0]: v[2] for v in vids}
    X = {"train": [], "val": []}; Y = {"train": [], "val": []}
    for c in range(len(names)):
        cv = [v for v in vids if v[1] == c]
        tr, va = p2.split_groups([Path(v[0] + ".npy") for v in cv], groups, rng)
        for split, sel in [("train", {p.stem for p in tr}), ("val", {p.stem for p in va})]:
            for v in cv:
                if v[0] in sel:
                    seqs = p2.create_sequences(v[3])
                    X[split] += seqs; Y[split] += [c] * len(seqs)
    Xt, yt = np.asarray(X["train"], np.float32), np.asarray(Y["train"])
    Xv, yv = np.asarray(X["val"], np.float32), np.asarray(Y["val"])
    rows = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        _, hist = train_model(mlp(8, Xt.shape[1:]), Xt, yt, seed=seed, X_val=Xv, y_val=yv)
        acc = [h["val_acc"] for h in hist]
        rows.append(dict(seed=seed, best_epoch_acc=max(acc), last_epoch_acc=acc[-1]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "E1_single_split_seeds.csv", index=False)
    print(df.to_string(index=False))
    return df


def E1():
    """진단: 검증 영상 9개, 최고 epoch 선택 → 같은 설정도 seed에 따라 점수가 크게 흔들림
    바꾼 것: 평가 방식을 원본 영상 단위 6겹 교차 검증 + 고정 30 epoch + seed 3개로"""
    single_split_spread()
    res = cross_validate(mlp, raw_feature, track_curve=True, version="v1")
    return save("E1_mlp_cv", res)


def E2():
    """진단(E1): 학습 99%·검증 55%의 과적합, 영상마다 다른 촬영 각도를 외움
    바꾼 것: 학습 때 세로축 무작위 회전 + 좌우 반전 증강 (모델·평가 방식은 E1과 같음)"""
    res = cross_validate(mlp, raw_feature, track_curve=True, augment=rotate_mirror, version="v1")
    return save("E2_mlp_rotmirror", res)


def cnn(n_classes, shape):
    return ActionCNN(n_features=shape[1], num_classes=n_classes)


def E3():
    """진단(E2): 남은 혼동(알파인-스노보드, 스키점프-스피드스케이팅)은 멈춘 자세는 비슷하고
    움직임이 다른 쌍. MLP는 30프레임을 펼쳐 넣어 프레임 사이 변화를 직접 보지 못함
    바꾼 것: 모델을 시간축 1D CNN으로 (증강·평가 방식은 E2와 같음)"""
    res = cross_validate(cnn, raw_feature, track_curve=True, augment=rotate_mirror, version="v1")
    return save("E3_cnn_rotmirror", res)


def E4():
    """진단(E3): 스키점프 정답이 스피드스케이팅으로 감. 스키점프 클래스 안에 라벨 기준
    ("웅크린 자세에서 도약한 뒤 ... 비행 자세")에 맞지 않는 도움닫기만 있는 구간이 섞여 있음
    바꾼 것: 데이터 - 스키점프 구간을 라벨 기준대로 정리 (data/segments.csv)
      ski_jumping_01: 0.0-1.7초(도움닫기) → 3.6-5.3초(비행)
      ski_jumping_06: 2.8-6.0초(착지 후 서 있는 장면 포함) → 2.4-4.0초(도약)
    모델·증강·평가 방식은 E3와 같음. E1~E3는 정리 전 데이터(results/experiments에 기록)"""
    res = cross_validate(cnn, raw_feature, track_curve=True, augment=rotate_mirror, version="v2")
    return save("E4_cnn_sjclean", res)


def E5():
    """진단(E4): 스키점프 비행 영상 02·04·05가 계속 스피드스케이팅·크로스컨트리로 감.
    비행 장면 윈도우의 약 60%가 같은 원본(04·05)이라, 이들이 검증으로 빠지면 학습에 비행 장면이 거의 없음
    바꾼 것: 데이터 - 서로 다른 원본의 스키점프 비행 영상 3개 추가 (ski_jumping_07~09)
    모델·증강·평가 방식은 E4와 같음"""
    res = cross_validate(cnn, raw_feature, track_curve=True, augment=rotate_mirror)
    return save("E5_cnn_sjmore", res)


def E6():
    """진단(E5): 가장 큰 혼동은 알파인-스노보드. 두 종목의 차이는 진행 방향에 대해 몸이 정면인가 옆인가인데,
    MediaPipe 3D 좌표는 엉덩이 중심이 원점이라 이동 방향 정보가 없음
    바꾼 것: 입력 - 화면 속 엉덩이 이동(몸통 길이로 나눈 프레임당 이동)을 34번째 점으로 추가 (99 -> 102)
    회전·좌우 반전 증강은 이 벡터에도 똑같이 적용해 몸과 이동 방향의 관계를 유지. 모델·평가는 E5와 같음"""
    res = cross_validate(cnn, raw_feature, track_curve=True, augment=rotate_mirror, add_motion=True)
    return save("E6_cnn_motion", res)


def FINAL():
    """최종 비교: 같은 최종 데이터(E5)에서 제공 베이스라인 MLP(증강 없음) vs 최종 모델(1D CNN + 증강)"""
    base = save("FINAL_baseline_mlp", cross_validate(mlp, raw_feature, track_curve=True))
    final = save("FINAL_cnn", cross_validate(cnn, raw_feature, track_curve=True, augment=rotate_mirror))
    return base, final


EXPERIMENTS = {"E1": E1, "E2": E2, "E3": E3, "E4": E4, "E5": E5, "E6": E6, "FINAL": FINAL}

if __name__ == "__main__":
    for name in (sys.argv[1:] or EXPERIMENTS):
        EXPERIMENTS[name]()
