
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==================================
# 1. 設定
# ==================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_DIR
    / "classification"
    / "models"
    / "cnn_20261128_210552.pth"
)

IMAGE_WIDTH = 160
IMAGE_HEIGHT = 120

DEVICE = torch.device("cpu")


# ==================================
# 2. CNNモデル
# ==================================

class CNN(nn.Module):

    def __init__(self, num_classes):

        super().__init__()

        self.features = nn.Sequential(

            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.AdaptiveAvgPool2d((4, 4))
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.features(x)
        x = self.classifier(x)

        return x


# ==================================
# 3. 学習済みモデルの読み込み
# ==================================

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

class_names = checkpoint["class_names"]

model = CNN(len(class_names)).to(DEVICE)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("学習済みモデルの読み込み完了")
print(f"分類クラス: {class_names}")


# ==================================
# 4. 画像の入力
# ==================================

image_input = input(
    "\n予測したいGEI画像のパスを入力してください：\n"
).strip().strip('"')

image_path = Path(image_input)

if not image_path.is_absolute():
    image_path = PROJECT_DIR / image_path

if not image_path.exists():
    raise FileNotFoundError(
        f"画像が見つかりません: {image_path}"
    )


# ==================================
# 5. 画像の前処理
# ==================================

image = Image.open(image_path).convert("L")

image = image.resize(
    (IMAGE_WIDTH, IMAGE_HEIGHT),
    Image.Resampling.BILINEAR
)

image = np.asarray(
    image,
    dtype=np.float32
) / 255.0

image = torch.from_numpy(image).unsqueeze(0).unsqueeze(0)


# ==================================
# 6. 予測
# ==================================

with torch.no_grad():

    output = model(image)

    probabilities = F.softmax(output, dim=1)

    predicted_index = torch.argmax(
        probabilities,
        dim=1
    ).item()


# ==================================
# 7. 結果表示
# ==================================

print("\n==============================")
print("予測結果")
print("==============================")

for index, class_name in enumerate(class_names):

    probability = probabilities[0][index].item() * 100

    print(
        f"{class_name}: {probability:.2f}%"
    )

print("------------------------------")

print(
    f"予測された重量: {class_names[predicted_index]}"
)

print(f"入力画像: {image_path.name}")
