"""
p4 (최종 모델용): 테스트 영상 하나를 combo 모델로 예측하고, 데모 영상까지 만들기

학습 때와 똑같은 순서로 처리해야 예측이 맞게 나옴
  1. 키포인트(.npz) 불러오기
  2. 후처리: 바닥 맞춤 + Savitzky-Golay 스무딩      (p1_2와 같음)
  3. 특징: 좌표 99개 + 각도·거리 10개 = 109개        (p2_combo와 같음)
  4. 30프레임 조각마다 예측 → 확률과 라벨
  5. 결과 저장: results/<이름>_predictions.csv, results/<이름>_demo.mp4
"""
from pathlib import Path
import sys
import json

import cv2
import numpy as np
import pandas as pd
import torch
from scipy.signal import savgol_filter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from p3_train_mlp import ActionMLP          # 학습 때와 같은 모델 구조
from p2_combo import motion_to_combo        # 학습 때와 같은 특징 계산 (좌표 99 + 각도·거리 10)

# ▼ 테스트할 영상
TRUE_LABEL = "Skater jump"
NPZ_PATH = ROOT / "data" / "test_keypoints" / "Skater jump" / "my_skater.npz"
VIDEO_PATH = ROOT / "data" / "test_videos" / "my_skater.mp4"

MODEL_PATH = ROOT / "checkpoints" / "best_mlp_combo.pth"
LABEL_PATH = ROOT / "data" / "dataset_combo" / "labels.json"
OUT_DIR = ROOT / "results"
OUT_DIR.mkdir(exist_ok=True)

SEQ_LENGTH = 30
STRIDE = 15


# ---------- 1. 키포인트 불러오기 ----------
def load_keypoints(npz_path):
    """return: motion (T,33,3), frame_ids (T,) = 각 행이 원본 영상의 몇 번째 프레임인지"""
    data = np.load(npz_path, allow_pickle=True)["data"]
    df = pd.DataFrame(data, columns=["frame", "landmark", "x", "y", "z", "visibility"])
    motion, frame_ids = [], []
    for f, group in df.groupby("frame"):
        pts = group.sort_values("landmark")[["x", "y", "z"]].to_numpy(dtype=np.float32)
        if pts.shape == (33, 3):
            motion.append(pts)
            frame_ids.append(int(f))
    return np.asarray(motion, dtype=np.float32), np.asarray(frame_ids)


# ---------- 2. 후처리 (p1_2와 같음) ----------
def post_process(seq):
    seq = seq.copy()
    foot_y = np.minimum(seq[:, 31, 1], seq[:, 32, 1])     # 바닥 맞춤
    seq[:, :, 1] -= foot_y[:, None]
    seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    if len(seq) >= 9:                                     # Savgol 스무딩
        seq = savgol_filter(seq, window_length=9, polyorder=2, axis=0)
        seq[:, :, 1] = np.maximum(seq[:, :, 1], 0)
    return seq.astype(np.float32)


def main():
    with open(LABEL_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    names = sorted(labels, key=labels.get)               # 번호 순서대로 이름

    model = ActionMLP(input_size=SEQ_LENGTH * 109, num_classes=len(labels))
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()

    # 1~3. 불러오기 → 후처리 → 특징
    motion, frame_ids = load_keypoints(NPZ_PATH)
    features = motion_to_combo(post_process(motion))      # (T, 109)

    starts = list(range(0, len(features) - SEQ_LENGTH + 1, STRIDE))
    if not starts:
        raise ValueError("사람이 인식된 프레임이 30개보다 적어요.")
    X = np.stack([features[s:s + SEQ_LENGTH] for s in starts])

    # 4. 조각마다 예측
    with torch.no_grad():
        probs = torch.softmax(model(torch.tensor(X)), dim=1).numpy()   # (조각 수, 3)
    pred = probs.argmax(axis=1)

    # 조각 결과 표
    rows = []
    for i, s in enumerate(starts):
        rows.append({
            "start_frame": frame_ids[s],
            "end_frame": frame_ids[s + SEQ_LENGTH - 1],
            "predicted": names[pred[i]],
            "confidence": round(float(probs[i, pred[i]]), 3),
            "correct": names[pred[i]] == TRUE_LABEL,
            **{f"p_{n}": round(float(probs[i, j]), 3) for j, n in enumerate(names)},
        })
    table = pd.DataFrame(rows)
    table.to_csv(OUT_DIR / f"{NPZ_PATH.stem}_predictions.csv", index=False, encoding="utf-8-sig")

    # 영상 전체 판정 = 모든 조각 확률의 평균
    avg = probs.mean(axis=0)
    print(f"\n영상: {NPZ_PATH.name}  (정답: {TRUE_LABEL})")
    print(f"조각 {len(starts)}개 중 정답 {int(table['correct'].sum())}개 ({table['correct'].mean():.1%})")
    for j, n in enumerate(names):
        print(f"  {n:12s} 평균 확률 {avg[j]:.3f}")
    print(f"영상 전체 예측: {names[avg.argmax()]}")
    print(f"조각별 결과 → results/{NPZ_PATH.stem}_predictions.csv")

    # 5. 데모 영상: 원본 위에 조각별 예측과 확신도 표시
    if VIDEO_PATH.exists():
        make_demo(table)
    else:
        print(f"(원본 영상이 없어 데모 영상은 건너뜀: {VIDEO_PATH})")


def make_demo(table):
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = OUT_DIR / f"{NPZ_PATH.stem}_demo.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    centers = ((table["start_frame"] + table["end_frame"]) / 2).to_numpy()
    f = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # 지금 프레임과 가장 가까운 조각의 예측을 표시
        i = int(np.abs(centers - f).argmin())
        r = table.iloc[i]
        inside = r["start_frame"] - STRIDE <= f <= r["end_frame"] + STRIDE
        if inside:
            color = (60, 180, 75) if r["correct"] else (40, 40, 220)     # 맞으면 초록, 틀리면 빨강 (BGR)
            text = f"{r['predicted']}  {r['confidence']:.2f}"
        else:
            color, text = (150, 150, 150), "no person"
        cv2.rectangle(frame, (0, 0), (w, 70), (0, 0, 0), -1)
        cv2.putText(frame, text, (15, 48), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3, cv2.LINE_AA)
        cv2.putText(frame, f"true: {TRUE_LABEL}", (15, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        writer.write(frame)
        f += 1

    cap.release()
    writer.release()
    print(f"데모 영상 → results/{out_path.name}")


if __name__ == "__main__":
    main()