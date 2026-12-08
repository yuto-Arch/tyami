
import cv2
from pathlib import Path

# ==================================
# 1. 設定
# ==================================

video_path = Path(
    r"C:\Users\yutok\イベントカメラ\0kg_trial04.avi"
)

output_dir = Path(
    r"C:\Users\yutok\event_backpack_research_v2\results\0kg_trial04_images_007sec"
)

interval = 0.07  # 0.07秒間隔

output_dir.mkdir(parents=True, exist_ok=True)

# ==================================
# 2. 動画読み込み
# ==================================

cap = cv2.VideoCapture(str(video_path))

if not cap.isOpened():
    raise RuntimeError("動画を開けませんでした")

fps = cap.get(cv2.CAP_PROP_FPS)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

if fps <= 0:
    raise RuntimeError("動画のFPSを取得できませんでした")

duration = total_frames / fps

print(f"FPS: {fps}")
print(f"総フレーム数: {total_frames}")
print(f"動画時間: {duration:.2f}秒")

# ==================================
# 3. フレーム抽出
# ==================================

frame_interval = max(1, round(fps * interval))

saved_count = 0
frame_number = 0

while True:

    ret, frame = cap.read()

    if not ret:
        break

    if frame_number % frame_interval == 0:

        output_path = output_dir / (
            f"frame_{saved_count:05d}.png"
        )

        cv2.imwrite(str(output_path), frame)

        saved_count += 1

    frame_number += 1

cap.release()

print("\n===== 抽出完了 =====")
print(f"抽出枚数: {saved_count}")
print(f"保存先: {output_dir}")
