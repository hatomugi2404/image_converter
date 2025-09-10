from PIL import Image
import numpy as np
from skimage import color

# --- 設定 ---
# 入力画像のパス
INPUT_PATH = "resized.jpg"
# 出力画像のパス
OUTPUT_PATH = "color_converted.jpg"

# 使用するカラーパレット（RGB値で指定）
PALETTE = [
    (0, 0, 0),
    (60, 60, 60),
    (120, 120, 120),
    (170, 170, 170),
    (210, 210, 210),
    (255, 255, 255),
    (96, 0, 24),
    (165, 14, 30),
    (237, 28, 36),
    (250, 128, 114),
    (228, 92, 26),
    (255, 127, 39),
    (246, 170, 9),
    (249, 221, 59),
    (255, 250, 188),
    (156, 132, 49),
    (197, 173, 49),
    (232, 212, 95),
    (74, 107, 58),
    (90, 148, 74),
    (132, 197, 115),
    (14, 185, 104),
    (19, 230, 123),
    (135, 255, 94),
    (12, 129, 110),
    (16, 174, 166),
    (19, 225, 190),
    (15, 121, 159),
    (96, 247, 242),
    (187, 250, 242),
    (40, 80, 158),
    (64, 147, 228),
    (125, 199, 255),
    (77, 49, 184),
    (107, 80, 246),
    (153, 177, 251),
    (74, 66, 132),
    (122, 113, 196),
    (181, 174, 241),
    (120, 12, 153),
    (170, 56, 185),
    (224, 159, 249),
    (203, 0, 122),
    (236, 31, 128),
    (243, 141, 169),
    (155, 82, 73),
    (209, 128, 120),
    (250, 182, 164),
    (104, 70, 52),
    (149, 104, 42),
    (219, 164, 99),
    (123, 99, 82),
    (156, 132, 107),
    (214, 181, 148),
    (209, 128, 81),
    (248, 178, 119),
    (255, 197, 165),
    (109, 100, 63),
    (148, 140, 107),
    (205, 197, 158),
    (51, 57, 65),
    (109, 117, 141),
    (179, 185, 209)
]

# 入力画像
img = Image.open(INPUT_PATH).convert("RGB")
img_array = np.array(img, dtype=np.uint8)

# 画像をLabに変換（float32でメモリ削減）
img_lab = color.rgb2lab(img_array / 255.0).astype(np.float32)

# パレットをLabに変換
palette_rgb = np.array(PALETTE, dtype=np.uint8).reshape(-1, 1, 3)
palette_lab = color.rgb2lab(palette_rgb / 255.0).astype(np.float32)[:, 0, :]

# 出力用
h, w, _ = img_array.shape
nearest_idx = np.zeros((h, w), dtype=np.int32)
min_dist = np.full((h, w), np.inf, dtype=np.float32)

# 1色ずつ距離を計算して更新
for i, p_lab in enumerate(palette_lab):
    diff = img_lab - p_lab  # (H, W, 3)
    dist = np.linalg.norm(diff, axis=2)  # (H, W)
    mask = dist < min_dist
    nearest_idx[mask] = i
    min_dist[mask] = dist[mask]

# 出力画像を生成
out_array = np.array(PALETTE, dtype=np.uint8)[nearest_idx]
out_img = Image.fromarray(out_array.astype(np.uint8))
out_img.save(OUTPUT_PATH)

print("変換完了:", OUTPUT_PATH)