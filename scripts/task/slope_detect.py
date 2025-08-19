import os
import cv2
import distance
import test_detect_rect
import shape_measure

# ── 读取 params.txt 中 p4，单位 0.1 mm ──
params = os.path.join(os.path.dirname(__file__), "params.txt")
bias_cm = 0.0  # 偏置（厘米）
try:
    with open(params) as f:
        for kv in f.read().split(','):
            k, v = map(str.strip, kv.split('='))
            if k == 'p4':
                bias_cm = float(v) * 0.01  # 0.1 mm → cm
                break
except Exception as e:
    print(f"Warning: {e} (bias=0)")

# ── 测距 & 形状检测 ──
info = test_detect_rect.detect_rectangles()
distance_mm = distance.estimate_distance(info)

img = cv2.imread("step_9_a4_binary_morph.jpg")
shape_info = shape_measure.detect_x_and_shapes(img)
print(f"未加偏置的最小正方形边长: {shape_info['min_square_side_cm']:.2f} cm")
shape_info["min_square_side_cm"] += bias_cm


print("1111111")
print(f" {bias_cm:.3f} ")
print("2222222")
# ── 输出 ──
print("\n=== 检测到的形状信息 ===")
shapes = shape_info.get("shapes", [])

if len(shapes) == 1 and shapes[0]["type"] != "complex":
    s = shapes[0]
    val = s.get("side_cm") or s.get("diameter_cm")
    print(f"{s['type']} 的 x: {val:.2f} cm")
else:
    if not shapes:
        print("未检测到形状")
    else:
        print(f"形状数量: {len(shapes)}")
        if any(s["type"] == "complex" for s in shapes):
            print(f"最小正方形边长: {shape_info['min_square_side_cm']:.2f} cm")

print(f"测距结果 D: {distance_mm:.2f} mm")
