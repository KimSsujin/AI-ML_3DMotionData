import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw_keypoints"
PROC = ROOT / "data" / "processed"
OUT = ROOT / "data" / "processed_by_class"

for npz in RAW.glob("*/*.npz"):              # 클래스 폴더 안의 .npz를 하나씩
    cls = npz.parent.name                    # 클래스 이름
    src = PROC / f"{npz.stem}_smooth.npy"    # 같은 영상의 후처리 파일
    dst = OUT / cls
    dst.mkdir(parents=True, exist_ok=True)   # 폴더가 없으면 만듦
    if src.exists():
        shutil.copy(src, dst / src.name)
        print("복사:", cls, src.name)
    else:
        print("없음:", src.name)