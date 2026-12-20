# scripts/download_and_extract.py

import os
import sys
import cv2
import numpy as np
import pandas as pd
from pytubefix import YouTube
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_VIDEO_DIR = os.path.join(ROOT, "data", "raw_videos")
RAW_KEYPOINT_DIR = os.path.join(ROOT, "data", "raw_keypoints")
RAW_TEST_DIR = os.path.join(ROOT, "data", "test_keypoints")

os.makedirs(RAW_VIDEO_DIR, exist_ok=True)
os.makedirs(RAW_KEYPOINT_DIR, exist_ok=True)

mp_pose = mp.solutions.pose
pose_model = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=2,
    smooth_landmarks=True,
    enable_segmentation=False,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def download_youtube(url):
    yt = YouTube(url)
    # name = yt.title.replace(" ", "_").replace("/", "_")
    name = yt.video_id
    filepath = f"{RAW_VIDEO_DIR}/{name}.mp4"
    yt.streams.filter(file_extension='mp4').first().download(
        output_path=RAW_VIDEO_DIR,
        filename=f"{name}.mp4"
    )
    print(f"🎬 Downloaded → {filepath}")
    return filepath, name


def extract_3d_keypoints(video_path, dir_path =RAW_KEYPOINT_DIR, name ="Data"):
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    pose_rows = []

    pbar = tqdm(total=total_frames, desc="Extracting BlazePose 3D",
                ascii=True,          # unicode 막대 → ASCII 막대로 변경
                dynamic_ncols=False,  # 윈도우 콘솔 버그 방지,
                disable=True
                )
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = pose_model.process(rgb)

        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                pose_rows.append({
                    "frame": frame_idx,
                    "landmark": i,
                    "x": lm.x,
                    "y": -lm.y,      # flip for unity-like coords
                    "z": lm.z,
                    "visibility": lm.visibility,
                })

        frame_idx += 1
        pbar.update(1)
    cap.release()
    pbar.close()

    df = pd.DataFrame(pose_rows)

    # extract local positions from pelvis


    out_path = f"{dir_path}/{name}.npz"
    np.savez(out_path, data=df.to_numpy())
    print(f"📌 Saved 3D keypoints → {out_path}")

def main():
    url_list=[#Squte
              "https://www.youtube.com/shorts/rcJP4Lgd7Fg",
              "https://www.youtube.com/shorts/oG7FG_9nQds",
              "https://www.youtube.com/shorts/4Ntle88WdKU",
              "https://www.youtube.com/shorts/3fl7uYmiMVw",
              "https://youtu.be/xqvCmoLULNY?si=UTIwc8_wUl_Rm80U"
              
              #Skater jump
              "https://www.youtube.com/shorts/p1sVzILNAoM",
              "https://www.youtube.com/shorts/_C5YduL30Ho",
              "https://www.youtube.com/shorts/el_HLUDDYJs",
              "https://www.youtube.com/shorts/dXgo7F0F2_A",
              "https://www.youtube.com/watch?v=Z5oQDX6q2Fo",
              
              #Lunge
              "https://www.youtube.com/shorts/b_2qgdXT_QQ",
              "https://www.youtube.com/shorts/nFL4qalNlq8",
              "https://www.youtube.com/shorts/znEIXTGPCV0",
              "https://www.youtube.com/shorts/38xlLGfguz4",
              "https://www.youtube.com/shorts/wkPpcAqvats"
              ]
    for url in url_list:
        video_path, name = download_youtube(url)
        extract_3d_keypoints(video_path, RAW_KEYPOINT_DIR, name)
        # Optional : Diverse Types of Data

if __name__ == "__main__":
    tests = [
        ("Squat", "my_squat"),
        ("Squat", "my_squat2"),
        ("Lunge", "my_lunge"),
        ("Lunge", "my_lunge2"),
        ("Skater jump", "my_skater"),
    ]
    for cls, name in tests:
        video = os.path.join(ROOT, "data", "test_videos", name + ".mp4")
        out_dir = os.path.join(RAW_TEST_DIR, cls)
        os.makedirs(out_dir, exist_ok=True)
        extract_3d_keypoints(video, out_dir, name)