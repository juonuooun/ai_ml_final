# scripts/p2_create_dataset.py
#
# [Final Project] 학습·검증 데이터셋 생성
#   원본(제공 코드)에서 바꾼 점
#   1) 입력: p1_2 후처리 결과 data/processed/<클래스>/<이름>.npy (T, 33, 3)
#   2) 영상 단위 분할을 "원본 영상(group) 단위"로 변경
#      같은 유튜브 영상에서 자른 구간(data/sources.json의 group이 같은 영상)은
#      학습과 검증 중 한쪽에만 들어감 (데이터 누수 방지)
#   3) 어떤 영상이 학습/검증에 들어갔는지 data/dataset/split.json에 저장
#   윈도우(SEQ_LENGTH 30, STRIDE 15), VAL_RATIO 0.2, SEED 42는 제공 코드와 같음

from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "dataset"
SOURCES_PATH = ROOT / "data" / "sources.json"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def create_sequences(motion):
    """motion: (T, 33, 3) -> list of (SEQ_LENGTH, 99)"""
    if motion.ndim != 3 or motion.shape[1:] != (33, 3):
        raise ValueError(f"Invalid motion shape: {motion.shape}")
    if not np.isfinite(motion).all():
        raise ValueError("Motion contains NaN or Inf")
    return [motion[s:s + SEQ_LENGTH].reshape(SEQ_LENGTH, 99)
            for s in range(0, len(motion) - SEQ_LENGTH + 1, STRIDE)]


def split_groups(paths, groups, rng):
    """원본 영상(group) 단위로 학습/검증 분할"""
    uniq = sorted({groups[p.stem] for p in paths})
    rng.shuffle(uniq)
    if len(uniq) < 2:
        raise ValueError("Each class needs at least two source videos.")
    n_val = min(max(1, round(len(uniq) * VAL_RATIO)), len(uniq) - 1)
    val_groups = set(uniq[:n_val])
    train = [p for p in paths if groups[p.stem] not in val_groups]
    val = [p for p in paths if groups[p.stem] in val_groups]
    return train, val


def build_dataset():
    rng = np.random.default_rng(SEED)
    with open(SOURCES_PATH, encoding="utf-8") as f:
        groups = {k: v["group"] for k, v in json.load(f).items()}

    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}

    X = {"train": [], "val": []}
    y = {"train": [], "val": []}
    vid = {"train": [], "val": []}       # 윈도우마다 어느 영상에서 왔는지 (분석용)
    split_info = {}

    for d in class_dirs:
        paths = sorted(d.glob("*.npy"))
        train, val = split_groups(paths, groups, rng)
        split_info[d.name] = {"train": [p.stem for p in train], "val": [p.stem for p in val]}
        print(f"\nClass: {d.name}\n  Train videos: {len(train)}\n  Val videos:   {len(val)} {[p.stem for p in val]}")
        for split, sel in [("train", train), ("val", val)]:
            for p in sel:
                seqs = create_sequences(np.load(p))
                if not seqs:
                    print(f"  Skipped (too short): {p.name}")
                    continue
                X[split] += seqs
                y[split] += [labels[d.name]] * len(seqs)
                vid[split] += [p.stem] * len(seqs)

    for split in ["train", "val"]:
        np.save(OUTPUT_DIR / f"X_{split}.npy", np.asarray(X[split], dtype=np.float32))
        np.save(OUTPUT_DIR / f"y_{split}.npy", np.asarray(y[split], dtype=np.int64))
        np.save(OUTPUT_DIR / f"vid_{split}.npy", np.asarray(vid[split]))
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    with open(OUTPUT_DIR / "split.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2, ensure_ascii=False)

    print("\nDataset created successfully!")
    print("X_train:", np.shape(X["train"]), " X_val:", np.shape(X["val"]))
    print("Labels:", labels)


if __name__ == "__main__":
    build_dataset()
