# scripts/p1_2_post_processing.py
#
# [Final Project] 분류용 후처리
#   Assignment 02 후처리(p1_2_post_processing.py)에서 분류에 필요한 단계만 가져옴
#     A. 가려짐·튐 보간 (visibility < 0.5, 앞뒤 5프레임 중앙값에서 0.15~0.25 m 넘게 벗어난 좌표,
#        15프레임 이하만 선형 보간)
#     D. 5프레임 이동 평균
#   Assignment 02의 발 고정(IK), 카메라 이동 보정, 깊이 복원은 발을 바닥에 붙여 보이게 하는
#   시각화용이라 쓰지 않음
#   추가: MediaPipe가 사람을 못 찾은 프레임(행 없음)을 처리
#     - 영상 앞뒤의 미검출 프레임은 잘라 냄
#     - 중간의 미검출 구간은 A 단계에서 15프레임 이하면 보간, 더 길면 직전 값 유지(개수를 기록)
#
# 입력: data/raw_keypoints/<클래스>/<이름>.npz  (p1 결과)
#       data/test_keypoints/<클래스>/<이름>.npz (--test)
# 출력: data/processed/<클래스>/<이름>.npy       (T, 33, 3)
#       data/processed_test/<클래스>/<이름>.npy  (--test)
#       results/postprocess_log.csv (영상별 처리 통계)
#
# 사용법
#   python scripts/p1_2_post_processing.py                 # 학습·검증 영상
#   python scripts/p1_2_post_processing.py --test          # 테스트 영상
#   python scripts/p1_2_post_processing.py --no-outlier --no-smooth --out data/processed_raw   # 실험용

import os
import glob
import argparse
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VIS_THRESHOLD = 0.5
HAMPEL_HALF = 5
HAMPEL_MIN_DIST = 0.15
HAMPEL_MAX_DIST = 0.25
MAX_GAP = 15
SMOOTH_WINDOW = 5


def runs(mask):
    """True가 이어지는 구간 [(start, end_exclusive), ...]"""
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    return list(zip(np.where(d == 1)[0], np.where(d == -1)[0]))


def load_npz(path):
    """(N,6) [frame, landmark, x, y, z, visibility] -> world (T,33,3), vis (T,33), detected (T,)"""
    z = np.load(path, allow_pickle=True)
    data = z["data"].astype(float)
    T = int(z["num_frames"]) if "num_frames" in z else int(data[:, 0].max()) + 1
    arr = np.full((T, 33, 4), np.nan)
    arr[data[:, 0].astype(int), data[:, 1].astype(int)] = data[:, 2:6]
    detected = ~np.isnan(arr[:, 0, 0])
    return arr[..., :3], np.nan_to_num(arr[..., 3]), detected


def fill_missing(world, detected):
    """미검출 프레임을 앞쪽(없으면 뒤쪽) 검출 프레임 값으로 임시로 채움. A 단계에서 보간 대상으로 표시됨."""
    w = world.copy()
    idx = np.where(detected)[0]
    for t in np.where(~detected)[0]:
        prev = idx[idx < t]
        w[t] = w[prev[-1]] if len(prev) else w[idx[idx > t][0]]
    return w


def fix_outliers(world, vis):
    """A. Assignment 02와 같은 기준의 이상치·가려짐 보간 (화면 좌표 없이 3D 좌표만)."""
    T = len(world)
    w = world.copy()
    padded = np.pad(world, ((HAMPEL_HALF, HAMPEL_HALF), (0, 0), (0, 0)), mode="edge")
    windows = np.stack([padded[k:k + T] for k in range(2 * HAMPEL_HALF + 1)])
    med = np.median(windows, axis=0)
    dist = np.linalg.norm(world - med, axis=2)
    mad = np.median(np.linalg.norm(windows - med[None], axis=3), axis=0)
    outlier = dist > np.clip(3 * 1.4826 * mad, HAMPEL_MIN_DIST, HAMPEL_MAX_DIST)
    bad = (vis < VIS_THRESHOLD) | outlier
    filled = np.zeros_like(bad)
    for j in range(33):
        for s, e in runs(bad[:, j]):
            if e - s > MAX_GAP or s == 0 or e == T:
                continue
            a = (np.arange(s, e) - (s - 1)) / (e - (s - 1))
            w[s:e, j] = (1 - a)[:, None] * world[s - 1, j] + a[:, None] * world[e, j]
            filled[s:e, j] = True
    return w, bad, filled, outlier


def smooth(seq, window=SMOOTH_WINDOW):
    """D. 중앙 이동 평균 (지연 없음)"""
    half = window // 2
    out = np.empty_like(seq)
    for t in range(len(seq)):
        out[t] = seq[max(0, t - half):t + half + 1].mean(axis=0)
    return out


def process(path, use_outlier=True, use_smooth=True):
    world, vis, detected = load_npz(path)
    idx = np.where(detected)[0]
    world, vis, detected = world[idx[0]:idx[-1] + 1], vis[idx[0]:idx[-1] + 1], detected[idx[0]:idx[-1] + 1]
    vis = np.where(detected[:, None], vis, 0.0)            # 미검출 프레임 = visibility 0
    world = fill_missing(world, detected)
    long_gap = sum(e - s for s, e in runs(~detected) if e - s > MAX_GAP)
    stats = dict(frames=len(world), undetected=int((~detected).sum()), long_gap_frames=int(long_gap))
    if use_outlier:
        world, bad, filled, outlier = fix_outliers(world, vis)
        stats.update(outlier_pct=round(100 * outlier.mean(), 2), filled_pct=round(100 * filled.mean(), 2))
    if use_smooth:
        world = smooth(world)
    return world.astype(np.float32), stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true")
    ap.add_argument("--no-outlier", action="store_true")
    ap.add_argument("--no-smooth", action="store_true")
    ap.add_argument("--out", default=None, help="출력 폴더 (기본 data/processed 또는 data/processed_test)")
    args = ap.parse_args()

    src = os.path.join(ROOT, "data", "test_keypoints" if args.test else "raw_keypoints")
    out = args.out or os.path.join(ROOT, "data", "processed_test" if args.test else "processed")
    out = out if os.path.isabs(out) else os.path.join(ROOT, out)

    rows = []
    for path in sorted(glob.glob(os.path.join(src, "*", "*.npz"))):
        label = os.path.basename(os.path.dirname(path))
        name = os.path.splitext(os.path.basename(path))[0]
        seq, stats = process(path, not args.no_outlier, not args.no_smooth)
        os.makedirs(os.path.join(out, label), exist_ok=True)
        np.save(os.path.join(out, label, f"{name}.npy"), seq)
        rows.append(dict(label=label, name=name, **stats))
        print(f"{label:22s} {name:28s} {stats}")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    log = os.path.join(ROOT, "results", "postprocess_log" + ("_test" if args.test else "") + ".csv")
    pd.DataFrame(rows).to_csv(log, index=False)
    print(f"\n✅ {len(rows)}개 저장 → {out}\n   처리 통계 → {log}")


if __name__ == "__main__":
    main()
