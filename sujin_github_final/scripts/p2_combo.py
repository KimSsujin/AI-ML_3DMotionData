"""
실험 3: 좌표 + 관절 각도·거리 특징을 함께 넣기

진단: 실험 1(좌표)은 런지·스케이터 점프는 잘 구분했지만 촬영 각도가 바뀐 스쿼트를 못 맞힘(51.2%).
      실험 2(각도)는 스쿼트는 100% 맞혔지만 방향 정보가 없어 런지를 스케이터 점프로 틀림(16.2%).
변경: 두 입력을 이어 붙여 좌표의 방향 정보와 각도의 카메라 강건성을 함께 사용
      프레임마다 좌표 99개 + 특징 10개 = 109개 → 입력 모양 (N, 30, 109)

입력: data/processed_by_class/<클래스>/*_smooth.npy  (실험 1, 2와 같은 후처리 데이터)
출력: data/dataset_combo/
"""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "data" / "processed_by_class"
OUTPUT_DIR = ROOT / "data" / "dataset_combo"

SEQ_LENGTH = 30
STRIDE = 15
VAL_RATIO = 0.2
SEED = 42          # p2와 같은 시드 → 같은 영상이 검증으로 뽑힘 (공정한 비교)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# MediaPipe 관절 번호
L_SH, R_SH = 11, 12        # 어깨
L_EL, R_EL = 13, 14        # 팔꿈치
L_WR, R_WR = 15, 16        # 손목
L_HIP, R_HIP = 23, 24      # 엉덩이
L_KN, R_KN = 25, 26        # 무릎
L_AN, R_AN = 27, 28        # 발목

# (a, b, c) = b를 꼭짓점으로 하는 각도
ANGLES = [
    (L_HIP, L_KN, L_AN),   # 왼쪽 무릎 각도
    (R_HIP, R_KN, R_AN),   # 오른쪽 무릎 각도
    (L_SH, L_HIP, L_KN),   # 왼쪽 엉덩이 각도
    (R_SH, R_HIP, R_KN),   # 오른쪽 엉덩이 각도
    (L_SH, L_EL, L_WR),    # 왼쪽 팔꿈치 각도
    (R_SH, R_EL, R_WR),    # 오른쪽 팔꿈치 각도
    (L_EL, L_SH, L_HIP),   # 왼쪽 어깨 각도 (팔을 든 정도)
    (R_EL, R_SH, R_HIP),   # 오른쪽 어깨 각도
]


def joint_angle(motion, a, b, c):
    """(T,33,3) → (T,) 각도를 0~1로 정규화 (0 = 0°, 1 = 180°)"""
    ba = motion[:, a] - motion[:, b]
    bc = motion[:, c] - motion[:, b]
    cos = (ba * bc).sum(axis=1) / (np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1) + 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1, 1))) / 180.0


def motion_to_features(motion):
    """(T,33,3) → (T,10): 관절 각도 8개 + 거리 2개"""
    feats = [joint_angle(motion, a, b, c) for a, b, c in ANGLES]

    # 거리는 엉덩이 너비로 나눠서 키(체형)의 영향을 없앰
    hip_width = np.linalg.norm(motion[:, L_HIP] - motion[:, R_HIP], axis=1) + 1e-8
    feats.append(np.linalg.norm(motion[:, L_AN] - motion[:, R_AN], axis=1) / hip_width)  # 두 발 사이 거리
    feats.append(np.linalg.norm(motion[:, L_KN] - motion[:, R_KN], axis=1) / hip_width)  # 두 무릎 사이 거리

    return np.stack(feats, axis=1).astype(np.float32)


def motion_to_combo(motion):
    """(T,33,3) → (T,109): 좌표 99개 + 각도·거리 10개를 옆으로 이어 붙임"""
    coords = motion.reshape(len(motion), 99).astype(np.float32)   # 실험 1의 입력
    feats = motion_to_features(motion)                             # 실험 2의 입력
    return np.concatenate([coords, feats], axis=1)


def create_sequences(features):
    """(T,F) → 30프레임 조각 목록 [(30,F), ...]"""
    return [features[s:s + SEQ_LENGTH]
            for s in range(0, len(features) - SEQ_LENGTH + 1, STRIDE)]


def split_video_paths(paths, rng):
    """p2와 같은 방식: 영상 단위로 학습/검증 분리"""
    paths = list(paths)
    rng.shuffle(paths)
    n_val = max(1, round(len(paths) * VAL_RATIO))
    n_val = min(n_val, len(paths) - 1)
    return paths[n_val:], paths[:n_val]


def build_dataset():
    rng = np.random.default_rng(SEED)
    class_dirs = sorted(p for p in INPUT_DIR.iterdir() if p.is_dir())
    labels = {d.name: i for i, d in enumerate(class_dirs)}

    X_train, y_train, X_val, y_val = [], [], [], []

    for class_dir in class_dirs:
        label = labels[class_dir.name]
        paths = sorted(class_dir.glob("*_smooth.npy"))
        train_paths, val_paths = split_video_paths(paths, rng)
        print(f"{class_dir.name}: train {len(train_paths)} / val {len(val_paths)} videos  (val: {[p.name for p in val_paths]})")

        for X, y, selected in [(X_train, y_train, train_paths), (X_val, y_val, val_paths)]:
            for path in selected:
                seqs = create_sequences(motion_to_combo(np.load(path)))
                X.extend(seqs)
                y.extend([label] * len(seqs))

    X_train, X_val = np.asarray(X_train, np.float32), np.asarray(X_val, np.float32)
    y_train, y_val = np.asarray(y_train, np.int64), np.asarray(y_val, np.int64)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)
    with open(OUTPUT_DIR / "labels.json", "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)

    print("\nX_train:", X_train.shape, " X_val:", X_val.shape)
    print("Labels:", labels)


if __name__ == "__main__":
    build_dataset()
