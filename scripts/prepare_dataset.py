
from pathlib import Path
import shutil
import csv

# ==================================
# フォルダ設定
# ==================================

project_dir = Path(__file__).resolve().parents[2]

dataset_dir = project_dir / "classification" / "dataset"

# 元画像と撮影試行の対応
sources = {
    "0kg": {
        "trial03": project_dir / "results" / "GEI_dataset_0kg" / "adjusted"
    },
    "10kg": {
        "trial01": project_dir / "results" / "GEI_dataset_10kg" / "adjusted"
    }
}

# ==================================
# データ取り込み
# ==================================

manifest = []
total_count = 0

for label, trials in sources.items():

    for trial_name, source_dir in trials.items():

        destination_dir = dataset_dir / label / trial_name
        destination_dir.mkdir(parents=True, exist_ok=True)

        if not source_dir.exists():
            print(f"フォルダが見つかりません: {source_dir}")
            continue

        image_files = sorted(source_dir.glob("*.png"))

        copied_count = 0

        for image_path in image_files:

            destination = destination_dir / image_path.name

            shutil.copy2(image_path, destination)

            manifest.append([
                label,
                trial_name,
                image_path.name,
                str(destination.relative_to(project_dir))
            ])

            copied_count += 1
            total_count += 1

        print(
            f"{label} / {trial_name}: "
            f"{copied_count}枚取り込み"
        )

# ==================================
# データ管理CSVの作成
# ==================================

manifest_path = dataset_dir / "dataset_manifest.csv"

with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:

    writer = csv.writer(f)

    writer.writerow([
        "label",
        "trial",
        "filename",
        "dataset_path"
    ])

    writer.writerows(manifest)

# ==================================
# 結果表示
# ==================================

print("\n==============================")
print("データセット取り込み完了")
print("==============================")
print(f"合計画像数: {total_count}")
print(f"管理ファイル: {manifest_path}")
