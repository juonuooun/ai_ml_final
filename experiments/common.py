# experiments/common.py
# 실험 공통 코드: 데이터 불러오기, 원본 영상(group) 단위 교차 검증, 학습, 평가
#
# 평가 방식 (E1에서 정함)
#   - 각 클래스의 원본 영상(group)을 섞어 6개 묶음(fold)에 차례로 배정
#   - fold마다 그 fold의 영상은 검증, 나머지는 학습 → 모든 영상이 한 번씩 검증됨
#   - 고정 epoch 학습 후 마지막 모델로 평가 (검증 점수로 epoch를 고르지 않음)
#   - seed 3개 반복, 지표는 전체 영상을 모은 정확도의 평균 ± 표준편차

from pathlib import Path
import json
import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
SEQ_LENGTH, STRIDE = 30, 15
N_FOLDS = 6
SEEDS = [0, 1, 2]
SPLIT_SEED = 42


def screen_motion(name, label, T_proc):
    """E6: 화면 속 엉덩이 중심의 프레임당 이동을 3D 좌표계 방향의 벡터로 (T, 1, 3).
    p1이 저장한 2D 화면 좌표(image_data)에서 계산하고, 화면 속 몸통 길이로 나눠 크기를 맞춘다.
    p1_2와 같은 방식으로 앞뒤 미검출 프레임을 잘라 처리된 좌표와 프레임을 맞춘다."""
    z = np.load(ROOT / "data" / "raw_keypoints" / label / f"{name}.npz")
    img, W, H = z["image_data"], float(z["width"]), float(z["height"])
    T = int(z["num_frames"])
    arr = np.full((T, 33, 2), np.nan)
    arr[img[:, 0].astype(int), img[:, 1].astype(int)] = img[:, 2:4] * [W, H]
    det = ~np.isnan(arr[:, 0, 0])
    idx = np.where(det)[0]
    arr = arr[idx[0]:idx[-1] + 1]
    for t in range(len(arr)):                       # 미검출 프레임은 직전 값 유지
        if np.isnan(arr[t, 0, 0]):
            arr[t] = arr[t - 1]
    hip = arr[:, [23, 24]].mean(1)
    sho = arr[:, [11, 12]].mean(1)
    torso = np.median(np.linalg.norm(sho - hip, axis=1)) + 1e-6
    k = 5                                           # p1_2와 같은 5프레임 이동 평균
    hip_s = np.stack([hip[max(0, t - 2):t + 3].mean(0) for t in range(len(hip))])
    v = np.vstack([[0, 0], np.diff(hip_s, axis=0)]) / torso
    out = np.zeros((len(v), 1, 3), np.float32)
    out[:, 0, 0], out[:, 0, 1] = v[:, 0], -v[:, 1]  # 화면 아래쪽 = y 감소 (3D 좌표와 같은 방향)
    assert len(out) == T_proc, (name, len(out), T_proc)
    return out


# 실험 당시의 데이터 상태 (보고서 실험 표와 같은 데이터로 다시 돌리기 위함)
#   v1 (E1~E3): 스키점프 01·06이 정리 전 구간(data/raw_keypoints_v1), 07~09 없음
#   v2 (E4):    스키점프 01·06 정리 후, 07~09 없음
#   v3 (E5~):   스키점프 비행 영상 07~09 추가 (현재 data/processed)
ADDED_IN_V3 = {"ski_jumping_07", "ski_jumping_08", "ski_jumping_09"}


def load_videos(add_motion=False, version="v3"):
    """[(name, label_id, group, motion (T,33,3) 또는 (T,34,3))], class names"""
    with open(ROOT / "data" / "sources.json", encoding="utf-8") as f:
        src = json.load(f)
    names = sorted(p.name for p in PROC_DIR.iterdir() if p.is_dir())
    vids = []
    for i, c in enumerate(names):
        for p in sorted((PROC_DIR / c).glob("*.npy")):
            if version in ("v1", "v2") and p.stem in ADDED_IN_V3:
                continue
            old = ROOT / "data" / "raw_keypoints_v1" / c / f"{p.stem}.npz"
            if version == "v1" and old.exists():
                from p1_2_post_processing import process
                m = process(str(old))[0]
            else:
                m = np.load(p)
            if add_motion:
                m = np.concatenate([m, screen_motion(p.stem, c, len(m))], axis=1)
            vids.append((p.stem, i, src[p.stem]["group"], m))
    return vids, names


def make_folds(vids):
    """클래스별로 group을 섞어 fold 번호 배정 → {group: fold}"""
    rng = np.random.default_rng(SPLIT_SEED)
    fold_of = {}
    for c in sorted({v[1] for v in vids}):
        groups = sorted({v[2] for v in vids if v[1] == c})
        rng.shuffle(groups)
        for k, g in enumerate(groups):
            fold_of[g] = k % N_FOLDS
    return fold_of


def windows(motion, seq=SEQ_LENGTH, stride=STRIDE):
    return [motion[s:s + seq] for s in range(0, len(motion) - seq + 1, stride)]


def to_xy(vids, feature_fn):
    X, y, vid = [], [], []
    for name, label, _, m in vids:
        for w in windows(m):
            X.append(feature_fn(w))
            y.append(label)
            vid.append(name)
    return np.asarray(X, np.float32), np.asarray(y, np.int64), np.asarray(vid)


def raw_feature(w):
    """제공 코드와 같은 입력: (30, 33, 3) -> (30, 99)"""
    return w.reshape(len(w), -1)


def train_model(model, X, y, epochs=30, lr=1e-3, batch=16, seed=0, augment=None,
                weight_decay=0.0, X_val=None, y_val=None):
    """고정 epoch 학습. augment(xb, gen) -> xb 를 주면 배치마다 적용. epoch별 기록 반환."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    Xt, yt = torch.from_numpy(X), torch.from_numpy(y)
    hist = []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(yt), generator=gen)
        tl, tc = 0.0, 0
        for i in range(0, len(perm), batch):
            b = perm[i:i + batch]
            xb, yb = Xt[b], yt[b]
            if augment is not None:
                xb = augment(xb, gen)
            opt.zero_grad()
            out = model(xb)
            loss = loss_fn(out, yb)
            loss.backward()
            opt.step()
            tl += loss.item() * len(b)
            tc += (out.argmax(1) == yb).sum().item()
        rec = dict(epoch=ep + 1, train_loss=tl / len(yt), train_acc=tc / len(yt))
        if X_val is not None:
            model.eval()
            with torch.no_grad():
                o = model(torch.from_numpy(X_val))
                rec["val_loss"] = loss_fn(o, torch.from_numpy(y_val)).item()
                rec["val_acc"] = (o.argmax(1).numpy() == y_val).mean()
        hist.append(rec)
    model.eval()
    return model, hist


def predict(model, X):
    with torch.no_grad():
        return torch.softmax(model(torch.from_numpy(X)), 1).numpy()


def cross_validate(make_model, feature_fn=raw_feature, seeds=SEEDS, track_curve=False,
                   add_motion=False, version="v3", **train_kw):
    """6겹 교차 검증 × seed. 반환: dict(지표 평균·표준편차, 영상별 예측, 학습 곡선)"""
    vids, names = load_videos(add_motion, version)
    fold_of = make_folds(vids)
    per_seed, curves, vid_rows = [], [], []
    for seed in seeds:
        all_y, all_p, all_vid = [], [], []
        for k in range(N_FOLDS):
            tr = [v for v in vids if fold_of[v[2]] != k]
            va = [v for v in vids if fold_of[v[2]] == k]
            if not va:
                continue
            Xtr, ytr, _ = to_xy(tr, feature_fn)
            Xva, yva, vva = to_xy(va, feature_fn)
            torch.manual_seed(seed * 100 + k)
            model = make_model(len(names), Xtr.shape[1:])
            model, hist = train_model(model, Xtr, ytr, seed=seed * 100 + k,
                                      X_val=Xva if track_curve else None,
                                      y_val=yva if track_curve else None, **train_kw)
            if track_curve:
                curves.append(hist)
            all_y.append(yva); all_p.append(predict(model, Xva)); all_vid.append(vva)
        y = np.concatenate(all_y); p = np.concatenate(all_p); vid = np.concatenate(all_vid)
        win_acc = float((p.argmax(1) == y).mean())
        vrows = []
        for v in dict.fromkeys(vid):
            m = vid == v
            pv = p[m].mean(0)
            vrows.append(dict(seed=seed, video=v, true=names[y[m][0]], pred=names[pv.argmax()],
                              confidence=float(pv.max()), window_acc=float((p[m].argmax(1) == y[m]).mean())))
        vid_acc = float(np.mean([r["true"] == r["pred"] for r in vrows]))
        cm = np.zeros((len(names), len(names)), int)
        for t, q in zip(y, p.argmax(1)):
            cm[t, q] += 1
        per_seed.append(dict(seed=seed, window_acc=win_acc, video_acc=vid_acc, cm=cm))
        vid_rows += vrows
    wa = np.array([s["window_acc"] for s in per_seed]); va_ = np.array([s["video_acc"] for s in per_seed])
    return dict(names=names, window_acc_mean=wa.mean(), window_acc_std=wa.std(),
                video_acc_mean=va_.mean(), video_acc_std=va_.std(), per_seed=per_seed,
                videos=vid_rows, curves=curves, cm=sum(s["cm"] for s in per_seed))
