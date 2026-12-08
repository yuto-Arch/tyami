
import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


# ==================================
# 1. 基本設定
# ==================================

PROJECT_DIR = Path(__file__).resolve().parents[2]

DATASET_DIR = PROJECT_DIR / "classification" / "dataset"
MODEL_DIR = PROJECT_DIR / "classification" / "models"
RESULT_DIR = PROJECT_DIR / "classification" / "results"

IMAGE_WIDTH = 160
IMAGE_HEIGHT = 120

BATCH_SIZE = 8
EPOCHS = 30
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# 実行ごとに異なる保存先を作る
run_id = datetime.now().strftime("%Y%m%d_%H%M%S")

run_dir = RESULT_DIR / f"run_{run_id}"
run_dir.mkdir(parents=True, exist_ok=True)


# ==================================
# 2. データセット読み込み
# ==================================

class GEIDataset(Dataset):

    def __init__(self, dataset_dir):

        self.samples = []

        # クラス名を自動取得
        self.class_names = sorted([
            folder.name
            for folder in dataset_dir.iterdir()
            if folder.is_dir()
            and any(folder.rglob("*.png"))
        ])

        if len(self.class_names) < 2:
            raise ValueError(
                "分類には2クラス以上の画像が必要です"
            )

        self.class_to_idx = {
            name: index
            for index, name in enumerate(self.class_names)
        }

        for class_name in self.class_names:

            class_dir = dataset_dir / class_name

            for image_path in sorted(class_dir.rglob("*.png")):

                # 画像を読み込み、グレースケールに統一
                self.samples.append((
                    image_path,
                    self.class_to_idx[class_name]
                ))

        if len(self.samples) == 0:
            raise ValueError("画像データがありません")

        print("\n===== データセット =====")

        for class_name in self.class_names:

            count = sum(
                1 for _, label in self.samples
                if label == self.class_to_idx[class_name]
            )

            print(f"{class_name}: {count}枚")

        print(f"合計: {len(self.samples)}枚")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        image_path, label = self.samples[index]

        image = Image.open(image_path).convert("L")

        image = image.resize(
            (IMAGE_WIDTH, IMAGE_HEIGHT),
            Image.Resampling.BILINEAR
        )

        image = np.asarray(
            image,
            dtype=np.float32
        ) / 255.0

        # チャンネル次元を追加
        image = torch.from_numpy(image).unsqueeze(0)

        return image, label


# ==================================
# 3. CNNモデル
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
# 4. データ読み込み
# ==================================

dataset = GEIDataset(DATASET_DIR)

data_loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

num_classes = len(dataset.class_names)

print("\n===== 学習設定 =====")
print(f"分類クラス: {dataset.class_names}")
print(f"画像サイズ: {IMAGE_WIDTH} x {IMAGE_HEIGHT}")
print(f"学習回数: {EPOCHS}")
print(f"実行環境: {DEVICE}")


# ==================================
# 5. モデル・損失関数・最適化
# ==================================

model = CNN(num_classes).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ==================================
# 6. 学習
# ==================================

history_path = run_dir / "training_history.csv"

history = []

print("\n===== 学習開始 =====")

for epoch in range(EPOCHS):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in data_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        # 勾配を初期化
        optimizer.zero_grad()

        # 順伝播
        outputs = model(images)

        # 損失計算
        loss = criterion(outputs, labels)

        # 逆伝播
        loss.backward()

        # パラメータ更新
        optimizer.step()

        total_loss += loss.item() * images.size(0)

        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

    average_loss = total_loss / total
    accuracy = correct / total * 100

    history.append([
        epoch + 1,
        average_loss,
        accuracy
    ])

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Loss: {average_loss:.4f} "
        f"Accuracy: {accuracy:.2f}%"
    )


# ==================================
# 7. 学習履歴を保存
# ==================================

with open(
    history_path,
    "w",
    newline="",
    encoding="utf-8-sig"
) as f:

    writer = csv.writer(f)

    writer.writerow([
        "epoch",
        "loss",
        "training_accuracy"
    ])

    writer.writerows(history)


# ==================================
# 8. 学習済みモデルを保存
# ==================================

model_path = MODEL_DIR / f"cnn_{run_id}.pth"

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "class_names": dataset.class_names,
        "image_width": IMAGE_WIDTH,
        "image_height": IMAGE_HEIGHT,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "run_id": run_id
    },
    model_path
)


# ==================================
# 9. 結果表示
# ==================================

print("\n================================")
print("CNN学習完了")
print("================================")

print(f"最終Loss: {history[-1][1]:.4f}")
print(f"学習データ上の正解率: {history[-1][2]:.2f}%")

print(f"\nモデル保存先: {model_path}")
print(f"学習履歴: {history_path}")
print(f"結果保存先: {run_dir}")
