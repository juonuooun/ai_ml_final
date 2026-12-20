# Winter Motion Game — 동계 올림픽 동작 분류

20242411 이주원

동계 올림픽 8개 종목의 동작을 MediaPipe 3D 키포인트로 분류하고, 동작을 따라 하면 그 종목의 경기장으로 배경이 바뀌는 게임 화면(Unity)을 만듭니다.
학습은 인터넷 영상(유튜브), 테스트는 직접 촬영한 영상으로 했습니다.

| 클래스 | 정답 기준 (몸으로 보이는 동작) |
|---|---|
| Ski_Jumping | 웅크린 자세에서 도약한 뒤 상체를 숙이고 팔을 몸 옆에 붙인 비행 자세 |
| Alpine_Skiing | 무릎을 굽힌 낮은 자세로 좌우로 몸을 기울이며 회전 |
| Snowboarding | 몸을 옆으로 돌린 자세, 무릎 굽힘, 팔을 벌려 균형 |
| Speed_Skating | 상체를 깊이 숙이고 다리를 옆으로 번갈아 밀기 |
| Figure_Skating | 한 발로 서서 회전(스핀)하거나 회전 점프 |
| Curling | 한 무릎을 굽히고 반대 다리를 뒤로 뻗은 런지 자세로 한 팔을 앞으로 |
| Ice_Hockey | 상체를 숙이고 두 손으로 스틱을 휘둘러 치는 샷 |
| Cross_Country_Skiing | 선 자세에서 팔과 다리를 번갈아 앞뒤로 (클래식 주법) |

## 1. 설치

Python 3.10

```bash
git clone https://github.com/juonuooun/ai_ml_final.git
cd ai_ml_final
python -m venv .venv && source .venv/bin/activate      # 또는: conda env create -f environment.yml
pip install -r requirements.txt
```

`make_backgrounds.py`(배경 그림)는 cairo 라이브러리가 필요합니다 (macOS: `brew install cairo`).

## 2. 학습 명령 (재실행 순서: p1_2 → p2 → p3 → p4)

원본 영상 없이 저장소의 키포인트(`data/raw_keypoints`, `data/test_keypoints`)만으로 실행됩니다.

```bash
python scripts/p1_2_post_processing.py           # 후처리 → data/processed/
python scripts/p1_2_post_processing.py --test    # 테스트 영상 후처리 → data/processed_test/
python scripts/p2_create_dataset.py              # 30프레임 윈도우, 원본 영상 단위 학습/검증 분할 → data/dataset/
python scripts/p3_train_mlp.py                   # 베이스라인 MLP → checkpoints/best_mlp.pth
python scripts/p3_train_cnn.py                   # 최종 모델 1D CNN → checkpoints/best_cnn.pth
python scripts/evaluate.py --model cnn --split test   # 정확도, 혼동 행렬 → results/
python experiments/run_experiments.py            # 실험 E1~E6, 최종 비교 → results/experiments/
```

`scripts/p1_create_raw_keypoints.py`는 원본 영상에서 키포인트를 다시 뽑을 때만 씁니다. 영상은 저장소에 없으므로 `data/sources.json`의 링크에서 받아 `data/raw_videos/<클래스>/`에 넣고, 사용 구간은 `data/segments.csv`를 따릅니다. MediaPipe 결과는 실행 환경에 따라 조금씩 달라지므로, 보고서 수치의 기준은 저장소의 키포인트 파일입니다.

## 3. 데모 실행

```bash
python scripts/p4_predict.py --input data/test_keypoints/Curling/Curling_test_01.npz --view   # 예측 + Viser 재생
python scripts/p4_predict.py --all-test          # 테스트 16개 → results/demo/ (Unity용 CSV, 프레임별 예측)
```

Unity 게임 화면:
1. 수업 Unity 프로젝트(BlazePose 장면, Mixamo 캐릭터)의 `Assets/Editor/`에 `unity/WinterDemoCapture.cs`를 넣습니다.
2. 메뉴 `Tools → Winter Demo Capture`를 실행하면 `results/demo/unity/`에 캐릭터 영상이 저장됩니다.
3. `python scripts/make_demo.py`로 경기장 배경(`data/backgrounds/`), 예측 표시, 입력 영상(얼굴 흐림)을 합성합니다.
   이 단계는 직접 촬영한 테스트 영상이 필요하며, 데모 영상은 E-class에만 제출합니다.

게임 규칙: 프레임마다 직전 30프레임으로 예측하고, 최근 15프레임의 확률을 평균 내서 확신도가 0.5 이상일 때만 배경을 바꿉니다.

## 4. 결과 요약

평가 방식은 원본 영상 단위 6겹 교차 검증(모든 학습 영상이 한 번씩 검증), 30 epoch 고정, seed 3개 평균 ± 표준편차입니다.

| 실험 | 바꾼 것 | 윈도우 정확도 | 영상 정확도 |
|---|---|---|---|
| E1 | 평가 방식 (검증 9개 → 교차 검증) | 55.1% ± 2.3 | 68.8% ± 1.7 |
| E2 | 세로축 회전·좌우 반전 증강 | 66.8% ± 0.8 | 71.5% ± 2.0 |
| E3 | 모델 MLP → 시간축 1D CNN | 66.6% ± 0.6 | 74.3% ± 1.0 |
| E4 | 스키점프 구간을 라벨 기준대로 정리 | 65.7% ± 1.4 | 72.2% ± 1.0 |
| E5 | 스키점프 비행 영상 3개 추가 (최종 데이터) | 70.5% ± 2.2 | 79.7% ± 0.9 |
| E6 | 화면 속 엉덩이 이동을 입력에 추가 (채택 안 함) | 68.0% ± 2.2 | 78.4% ± 1.6 |

최종 데이터에서 베이스라인과 비교:

| 모델 | 교차 검증 윈도우 | 교차 검증 영상 | 테스트 윈도우 | 테스트 영상 |
|---|---|---|---|---|
| 베이스라인 MLP | 59.1% ± 0.3 | 71.2% ± 0.9 | 17.7% | 25.0% (4/16) |
| 최종 1D CNN + 증강 | 70.5% ± 2.2 | 79.7% ± 0.9 | 16.6% | 12.5% (2/16) |

테스트(직접 촬영)에서는 대부분 피겨스케이팅으로 예측했습니다. 흉내 낸 동작이 선수보다 상체가 곧고 무릎을 덜 굽혀서(예: 스피드스케이팅 상체 기울기 학습 70° / 테스트 27°), 학습 데이터에서 곧게 선 유일한 클래스인 피겨스케이팅으로 쏠렸습니다. 혼동 행렬은 `results/confusion_cnn_test_windows.png`에 있습니다.

## 데이터

- 학습·검증: 유튜브 영상 51개 (클래스당 6개, 스키점프 9개), 서로 다른 원본 48개. 같은 원본에서 자른 구간은 학습/검증 한쪽에만 들어갑니다. 출처는 `data/sources.json`.
- 테스트: 본인이 실내에서 휴대폰을 고정하고 촬영(클래스당 정면·측면 2개, 16개). 학습·검증에 쓰지 않았습니다. 원본 영상은 올리지 않고 키포인트만 올립니다.
- 모든 영상은 초당 30프레임으로 맞춰 추출했습니다.

## 폴더 구성

| 경로 | 내용 |
|---|---|
| `scripts/` | p1 추출, p1_2 후처리, p2 데이터셋, p3 학습(MLP, CNN), p4 예측, 평가, 배경·데모 합성. `*_original.py`는 제공 코드 |
| `experiments/` | 실험 E1~E6 (`run_experiments.py`) |
| `data/raw_keypoints/`, `data/test_keypoints/` | MediaPipe 키포인트 (학습·검증, 테스트) |
| `data/raw_keypoints_v1/` | E1~E3 당시의 스키점프 01·06 구간 (실험 재현용) |
| `data/segments.csv`, `data/test_segments.csv` | 영상별 사용 구간, 원본 ID |
| `checkpoints/` | 학습된 모델 |
| `results/` | 정확도, 혼동 행렬, 학습 곡선, 실험 결과 |
| `unity/` | Unity 캡처 스크립트 |
