import cv2

img = cv2.imread("input.jpg")

# バイラテラルフィルタでエッジ保持
edge_preserve = cv2.bilateralFilter(img, d=18, sigmaColor=50, sigmaSpace=20)

# 縮小（Lanczosなど）
resized = cv2.resize(edge_preserve, (315, 180), interpolation=cv2.INTER_LANCZOS4)

cv2.imwrite("output.jpg", resized)
