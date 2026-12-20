# scripts/p1_create_raw_keypoints.py
#
# [Final Project] 동계 올림픽 동작 분류용 키포인트 추출
#   원본: p1_create_raw_keypoints_original.py, Assignment 02 수정본을 바탕으로 변경
#   1) 영상 목록과 사용할 구간(초)을 data/segments.csv에서 읽음
#      (label, name, file, start, end, group, url)
#      group = 원본 영상 ID. 같은 원본에서 자른 구간은 같은 group (p2에서 함께 분할)
#   2) 초당 30프레임으로 맞춤. 화면 녹화 영상은 프레임 간격이 일정하지 않아(17~60fps)
#      영상의 시간(타임스탬프)을 기준으로 1/30초마다 그 시점의 프레임을 사용
#   3) 영상마다 Pose 모델을 새로 생성 (앞 영상의 추적 상태가 이어지지 않도록)
#   4) "data" 키의 6열 형식은 원본과 같음 (p2, p4에서 그대로 읽음)
#      2D 화면 좌표, fps, 해상도를 함께 저장 (p1_2 후처리용)
#
# 사용법
#   python scripts/p1_create_raw_keypoints.py              # 학습 영상 전체 (segments.csv)
#   python scripts/p1_create_raw_keypoints.py --test       # data/test_videos/<클래스>/*.mp4·*.mov 전체 구간

import os
import sys
import csv
import glob
import json
import argparse
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
TEST_VIDEO_DIR = os.path.join(ROOT, "data", "test_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
TEST_KEYPOINT_DIR = os.path.join(ROOT, "data", "test_keypoints")
SEGMENTS_PATH = os.path.join(ROOT, "data", "segments.csv")
SOURCES_PATH = os.path.join(ROOT, "data", "sources.json")   # 보고서 출처 표기용

TARGET_FPS = 30.0

mp_pose = mp.solutions.pose
POSE_OPTIONS = dict(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)


def iter_resampled(cap, start_sec, end_sec):
    """1/30초 간격의 시점마다 (출력 프레임 번호, 원본 프레임) 반환.
    각 시점에는 그 시점까지 나온 마지막 원본 프레임을 사용한다."""
    t_next = start_sec
    out_idx = 0
    last = None
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if end_sec is not None and t > end_sec + 1e-6:
            break
        # 이 프레임이 나오기 전 시점들은 직전 프레임으로 채움
        while last is not None and t_next < t - 1e-6:
            if t_next >= start_sec and (end_sec is None or t_next <= end_sec):
                yield out_idx, last
                out_idx += 1
            t_next += 1.0 / TARGET_FPS
        last = frame
        if t >= t_next - 1e-6 and t >= start_sec:
            yield out_idx, frame
            out_idx += 1
            t_next += 1.0 / TARGET_FPS


def extract_3d_keypoints(video_path, dir_path, name, start_sec=None, end_sec=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"영상을 열 수 없습니다: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    start_sec = 0.0 if start_sec is None else float(start_sec)

    pose_rows, image_rows = [], []
    num_frames = detected = 0
    with mp_pose.Pose(**POSE_OPTIONS) as pose_model:
        for idx, frame in iter_resampled(cap, start_sec, end_sec):
            res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                detected += 1
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    pose_rows.append({"frame": idx, "landmark": i,
                                      "x": lm.x, "y": -lm.y, "z": lm.z,   # y: 위쪽이 +
                                      "visibility": lm.visibility})
                for i, lm in enumerate(res.pose_landmarks.landmark):
                    image_rows.append([idx, i, lm.x, lm.y, lm.z, lm.visibility])
            num_frames = idx + 1
    cap.release()
    if not pose_rows:
        raise RuntimeError("사람이 검출된 프레임이 없습니다.")

    os.makedirs(dir_path, exist_ok=True)
    out_path = os.path.join(dir_path, f"{name}.npz")
    np.savez(out_path,
             data=pd.DataFrame(pose_rows).to_numpy(),
             image_data=np.asarray(image_rows, dtype=np.float64),
             fps=TARGET_FPS, source_fps=src_fps, width=width, height=height,
             start_sec=start_sec, num_frames=num_frames)
    print(f"   {width}x{height}, 원본 {src_fps:.1f}fps → {TARGET_FPS:.0f}fps, "
          f"검출 {detected}/{num_frames} 프레임 → {out_path}")
    return detected, num_frames


def load_segments():
    with open(SEGMENTS_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["start"] = float(r["start"]) if r["start"] else None
        r["end"] = float(r["end"]) if r["end"] else None
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="직접 촬영한 테스트 영상 추출")
    ap.add_argument("--only", nargs="*", help="이 이름의 영상만 추출")
    args = ap.parse_args()

    if args.test:
        items = [{"label": os.path.basename(os.path.dirname(p)),
                  "name": os.path.splitext(os.path.basename(p))[0],
                  "file": os.path.relpath(p, TEST_VIDEO_DIR), "start": None, "end": None}
                 for p in sorted(glob.glob(os.path.join(TEST_VIDEO_DIR, "*", "*.*")))
                 if p.lower().endswith((".mp4", ".mov"))]
        video_dir, out_root = TEST_VIDEO_DIR, TEST_KEYPOINT_DIR
    else:
        items = load_segments()
        video_dir, out_root = RAW_VIDEO_DIR, RAW_KEYPOINT_DIR
        sources = {r["name"]: {"label": r["label"], "url": r["url"], "group": r["group"],
                               "start": r["start"], "end": r["end"]} for r in items}
        with open(SOURCES_PATH, "w", encoding="utf-8") as f:
            json.dump(sources, f, indent=2, ensure_ascii=False)

    if args.only:
        items = [r for r in items if r["name"] in args.only]

    failed, summary = [], []
    for r in items:
        print(f"\n=== {r['label']} / {r['name']} ===")
        try:
            d, n = extract_3d_keypoints(os.path.join(video_dir, r["file"]),
                                        os.path.join(out_root, r["label"]), r["name"],
                                        r["start"], r["end"])
            summary.append((r["label"], r["name"], n, d))
        except Exception as e:
            print(f"❌ 실패: {type(e).__name__}: {e}")
            failed.append(r["name"])

    print("\n클래스 / 영상 / 프레임 / 검출 프레임")
    for s in summary:
        print(f"  {s[0]:22s} {s[1]:28s} {s[2]:4d} {s[3]:4d} ({s[3] / max(s[2], 1):.0%})")
    if failed:
        print(f"\n실패한 영상: {', '.join(failed)}")
        sys.exit(1)
    print(f"\n✅ 영상 {len(summary)}개 완료")


if __name__ == "__main__":
    main()
