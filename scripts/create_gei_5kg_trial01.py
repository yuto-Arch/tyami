
import cv2
import json
import numpy as np
from pathlib import Path

# ==================================
# 1. フォルダ設定
# ==================================

image_dir = Path(
    r"C:\Users\yutok\event_backpack_research_v2\results\5kg_trial01_images_007sec"
)

json_dir = image_dir

output_dir = Path(
    r"C:\Users\yutok\event_backpack_research_v2\results\GEI_dataset_5kg_trial01"
)

raw_dir = output_dir / "raw"
adjusted_dir = output_dir / "adjusted"
median_dir = output_dir / "median3x3"

raw_dir.mkdir(parents=True, exist_ok=True)
adjusted_dir.mkdir(parents=True, exist_ok=True)
median_dir.mkdir(parents=True, exist_ok=True)

# ==================================
# 2. 歩行周期の指定
# ==================================

cycles = [
    (105, 125),
    (124, 144),
    (176, 196),
    (195, 214),
    (274, 294),
    (291, 311),
    (439, 459),
    (460, 480),
    (540, 561),
    (621, 644),
    (645, 668),
    (738, 759),
    (761, 783),
    (817, 839),
    (839, 861),
    (933, 953),
    (955, 977),
    (1014, 1036),
    (1039, 1060),
    (1124, 1144),
    (1145, 1166),
    (1206, 1229),
    (1230, 1250),
    (1320, 1340),
    (1341, 1363),
    (1405, 1425),
    (1426, 1447),
    (1516, 1536),
    (1535, 1557),
    (1596, 1618),
    (1619, 1639),
    (1698, 1718),
    (1721, 1742),
    (1776, 1798),
    (1800, 1822),
    (1891, 1913),
    (1919, 1941),
    (1983, 2005),
    (2007, 2031),
    (2098, 2118),
    (2120, 2142),
    (2180, 2202),
    (2204, 2226),
    (2293, 2313),
    (2316, 2337),
    (2377, 2398),
    (2398, 2420),
    (2491, 2511),
    (2515, 2536),
    (2568, 2589),
    (2677, 2698),
    (2698, 2718),
    (2759, 2780),
    (2782, 2804),
    (2871, 2892),
    (2893, 2915),
    (2956, 2978),
    (2979, 3001),
    (3067, 3087),
]

# ==================================
# 3. 画像サイズ設定
# ==================================

target_width = 360
target_height = 440

canvas_width = 640
canvas_height = 480

# ==================================
# 4. 1枚の画像を位置合わせ
# ==================================

def align_image(number):

    filename = f"frame_{number:05d}"

    image_path = image_dir / f"{filename}.png"
    json_path = json_dir / f"{filename}.json"

    img = cv2.imread(
        str(image_path),
        cv2.IMREAD_GRAYSCALE
    )

    if img is None:
        raise FileNotFoundError(
            f"画像が見つかりません: {image_path}"
        )

    if not json_path.exists():
        raise FileNotFoundError(
            f"JSONが見つかりません: {json_path}"
        )

    with open(json_path, "r", encoding="utf-8") as f:
        annotation = json.load(f)

    rectangles = [
        shape for shape in annotation["shapes"]
        if shape["shape_type"] == "rectangle"
    ]

    if len(rectangles) == 0:
        raise RuntimeError(
            f"{filename} に矩形アノテーションがありません"
        )

    points = rectangles[0]["points"]

    x1 = min(points[0][0], points[1][0])
    y1 = min(points[0][1], points[1][1])
    x2 = max(points[0][0], points[1][0])
    y2 = max(points[0][1], points[1][1])

    x1, y1, x2, y2 = map(
        lambda v: int(round(v)),
        [x1, y1, x2, y2]
    )

    h, w = img.shape

    x1 = max(0, min(x1, w))
    x2 = max(0, min(x2, w))
    y1 = max(0, min(y1, h))
    y2 = max(0, min(y2, h))

    if x2 <= x1 or y2 <= y1:
        raise RuntimeError(
            f"{filename} のアノテーション範囲が不正です"
        )

    # 人物領域を切り出す
    person = img[y1:y2, x1:x2]

    ph, pw = person.shape

    # 縦横比を維持してリサイズ
    scale = min(
        target_width / pw,
        target_height / ph
    )

    new_width = max(1, int(round(pw * scale)))
    new_height = max(1, int(round(ph * scale)))

    resized = cv2.resize(
        person,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    # キャンバス中央に配置
    canvas = np.zeros(
        (canvas_height, canvas_width),
        dtype=np.uint8
    )

    x_offset = (canvas_width - new_width) // 2
    y_offset = (canvas_height - new_height) // 2

    canvas[
        y_offset:y_offset + new_height,
        x_offset:x_offset + new_width
    ] = resized

    return canvas


# ==================================
# 5. GEIを一括生成
# ==================================

success_count = 0
error_count = 0

for cycle_start, cycle_end in cycles:

    print(f"\n処理中: {cycle_start}～{cycle_end}")

    output_name = (
        f"GEI_5kg_trial01_{cycle_start:06d}.png"
    )

    # 既存ファイルを上書きしない
    output_paths = [
        raw_dir / output_name,
        adjusted_dir / output_name,
        median_dir / output_name
    ]

    if any(path.exists() for path in output_paths):
        print(f"スキップ（既存ファイルあり）: {output_name}")
        error_count += 1
        continue

    aligned_images = []

    try:

        for number in range(cycle_start, cycle_end + 1):

            canvas = align_image(number)
            aligned_images.append(canvas)

        # 画像を平均化
        gei = np.mean(
            np.stack(aligned_images, axis=0),
            axis=0
        )

        gei = np.clip(
            gei, 0, 255
        ).astype(np.uint8)

        # raw画像を保存
        cv2.imwrite(
            str(raw_dir / output_name),
            gei
        )

        # 明るさ調整版を保存
        p1, p99 = np.percentile(
            gei, [1, 99]
        )

        if p99 > p1:
            adjusted = np.clip(
                (gei.astype(np.float32) - p1)
                * 255 / (p99 - p1),
                0,
                255
            ).astype(np.uint8)
        else:
            adjusted = gei.copy()

        cv2.imwrite(
            str(adjusted_dir / output_name),
            adjusted
        )

        # 中央値フィルタ3×3
        median = cv2.medianBlur(
            gei, 3
        )

        cv2.imwrite(
            str(median_dir / output_name),
            median
        )

        print(
            f"完了: {output_name} "
            f"（{len(aligned_images)}枚）"
        )

        success_count += 1

    except Exception as e:

        print(f"エラー: {cycle_start}～{cycle_end}")
        print(e)

        error_count += 1


# ==================================
# 6. 結果表示
# ==================================

print("\n==============================")
print("5kg GEI一括生成終了")
print("==============================")
print(f"指定区間: {len(cycles)}")
print(f"成功: {success_count}区間")
print(f"失敗・スキップ: {error_count}区間")
print(f"保存先: {output_dir.resolve()}")
