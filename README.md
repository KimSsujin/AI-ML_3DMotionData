# 홈트레이닝 하체 운동 분류 (Squat / Lunge / Skater jump)

MediaPipe로 영상에서 3D 관절 좌표(33개)를 뽑고, 후처리(바닥 맞춤 + Savitzky-Golay 스무딩)를 한 뒤
**좌표 99개 + 관절 각도·거리 10개 = 109개 특징**을 MLP 분류기에 넣어 **1초(30프레임) 구간마다** 운동을 분류합니다.

- 클래스: `Lunge`(0), `Skater jump`(1), `Squat`(2)
- 최종 모델: `checkpoints/best_mlp_combo.pth` (combo 특징, seed 42)

---

## 1. 환경 설치 / Setup

- Python **3.10**

```bash
conda create -n motion python=3.10
conda activate motion
pip install -r requirements.txt
```

---

## 2. 폴더 구조 / Repository

```
├── README.md
├── requirements.txt
├── scripts/
│   ├── p1_create_raw_keypoints.py   # (참고용) 유튜브 영상 → 키포인트 .npz
│   ├── p1_2_post_processing.py      # 후처리: 바닥 맞춤 + Savgol 스무딩
│   ├── copy_smooth.py               # 후처리 결과를 클래스별 폴더로 정리
│   ├── p2_combo.py                  # 30프레임 구간 + 109개 특징 데이터셋 (최종)
│   ├── p3_train_mlp.py              # MLP 학습 (최종 설정: combo, seed 42)
│   ├── p3_eval.py                   # 검증 데이터 혼동 행렬
│   ├── p4_predict_combo.py          # 테스트 영상 예측 + 데모 영상
│   ├── p2_create_dataset.py         # (실험용) 베이스라인·실험1 데이터셋 → data/dataset, data/dataset_smooth
│   ├── p2_angle.py                  # (실험용) 실험2 각도·거리 데이터셋 → data/dataset_angle
│   └── p1_3_plot_compare.py         # (참고용) 후처리 전후 그래프
├── utils/
│   └── viser_test.py                # 3D 포즈 뷰어
├── checkpoints/
│   ├── best_mlp_combo.pth           # 최종 모델 (실험3 combo)
│   ├── best_mlp.pth                 # 베이스라인
│   ├── best_mlp_smooth.pth          # 실험1 스무딩
│   └── best_mlp_angle.pth           # 실험2 각도·거리
├── data/
│   ├── raw_keypoints/               # 학습·검증용 키포인트 (유튜브 영상, 클래스별 5개)
│   │   ├── Lunge/
│   │   ├── Skater jump/
│   │   └── Squat/
│   ├── test_keypoints/              # 테스트용 키포인트 (직접 촬영, 학습·검증에 쓰지 않음)
│   │   ├── Lunge/                   #   my_lunge, my_lunge2
│   │   ├── Skater jump/             #   my_skater
│   │   └── Squat/                   #   my_squat, my_squat2
│   ├── dataset_combo/               # 최종 데이터셋 + labels.json (p2_combo.py가 만듦)
│   └── excluded/                    # 기준에 맞지 않아 뺀 영상 (Jag_9L-1htE)
└── results/                         # 혼동 행렬, 테스트 예측 결과 CSV
```

- 원본 영상과 데모 영상은 올리지 않고 **키포인트 파일만** 올렸습니다.
  그래서 `p1_create_raw_keypoints.py`는 실행하지 않아도 됩니다.
- `data/processed/`, `data/processed_by_class/`는 아래 1~2번을 실행하면 생깁니다.
- 실험용 데이터셋(`dataset`, `dataset_smooth`, `dataset_angle`)은 용량 때문에 올리지 않았고, 실험용 코드로 다시 만들 수 있습니다.

---

## 3. 재실행 순서 / How to rerun

**README.md가 있는 폴더에서** 순서대로 실행합니다.

```bash
python scripts/p1_2_post_processing.py   # 1) 후처리      → data/processed/*_smooth.npy
python scripts/copy_smooth.py            # 2) 클래스별 정리 → data/processed_by_class/
python scripts/p2_combo.py               # 3) 데이터셋     → data/dataset_combo/
python scripts/p3_train_mlp.py           # 4) 학습         → checkpoints/best_mlp_combo.pth
python scripts/p3_eval.py                # 5) 혼동 행렬     → results/confusion_matrix_combo.png
python scripts/p4_predict_combo.py       # 6) 테스트 예측   → results/
```

- 학습·검증 분할은 **영상 단위**입니다. 클래스마다 학습 4개 / 검증 1개 (seed 42)
- 검증 영상: Lunge `znEIXTGPCV0`, Skater jump `p1sVzILNAoM`, Squat `oG7FG_9nQds`
- 학습은 CPU에서 1분 안에 끝납니다. 컴퓨터(CPU/GPU)에 따라 정확도가 조금 다를 수 있습니다.
- 이미 학습된 모델로 예측만 해보려면 **6번만** 실행하면 됩니다.

---

## 4. 데모 실행 방법 / Demo

`scripts/p4_predict_combo.py` 위쪽 세 줄에서 테스트할 영상을 고른 뒤 실행합니다.

```python
TRUE_LABEL = "Skater jump"
NPZ_PATH = ROOT / "data" / "test_keypoints" / "Skater jump" / "my_skater.npz"
VIDEO_PATH = ROOT / "data" / "test_videos" / "my_skater.mp4"
```

| TRUE_LABEL | NPZ_PATH 파일 |
|---|---|
| `Squat` | `Squat/my_squat.npz`, `Squat/my_squat2.npz` |
| `Lunge` | `Lunge/my_lunge.npz`, `Lunge/my_lunge2.npz` |
| `Skater jump` | `Skater jump/my_skater.npz` |

```bash
python scripts/p4_predict_combo.py
```

출력
- 터미널: 1초 구간 중 맞힌 개수, 영상 전체 예측
- `results/<이름>_predictions.csv`: 구간별 예측 라벨, 확신도, 정답 여부, 클래스별 확률
- `results/<이름>_demo.mp4`: 원본 영상 위에 예측 라벨과 확신도 표시 (맞으면 초록, 틀리면 빨강)

원본 영상(`VIDEO_PATH`)이 없으면 **데모 영상만 건너뛰고** 예측 결과는 그대로 나옵니다.

---

## 5. 결과 요약 / Results

### 검증 (유튜브 영상, 클래스별 1개, 1초 구간 144개)

| 실험 | 입력 | 검증 정확도 (seed 42) | seed 0·1·2 평균 ± 표준편차 |
|---|---|---|---|
| 1. 스무딩 | 후처리 좌표 99 | 88.9% | 89.8 ± 2.9% |
| 2. 각도·거리 | 특징 10 | 67.4% | - |
| **3. combo (최종)** | **좌표 99 + 특징 10** | **87.5%** | **92.1 ± 8.1%** |

### 테스트 (직접 촬영한 영상 5개, 학습·검증에 쓰지 않음)

| 영상 | 정답 | 1초 구간 정답률 | 영상 전체 예측 |
|---|---|---|---|
| my_squat | Squat | 42 / 42 (100%) | Squat ✅ |
| my_squat2 | Squat | 40 / 41 (97.6%) | Squat ✅ |
| my_lunge | Lunge | 29 / 29 (100%) | Lunge ✅ |
| my_lunge2 | Lunge | 19 / 19 (100%) | Lunge ✅ |
| my_skater | Skater jump | 45 / 57 (78.9%) | Skater jump ✅ |
| **전체** | | **175 / 188 (93.1%)** | **5 / 5** |

- 영상 전체 예측은 5개 모두 맞았습니다.
- 가장 많이 틀린 경우: **스케이터 점프 → 런지** (12개 중 10개). 둘 다 다리를 크게 벌리는 동작이라 1초 구간만 보면 비슷합니다.
- 자세한 분석은 보고서(PDF)에 있습니다.
