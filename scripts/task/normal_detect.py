import distance
import test_detect_rect
import shape_measure
import cv2

info = test_detect_rect.detect_rectangles()

if info is None:
    raise RuntimeError("检测失败：未能获得A4纸角点信息")



distance_mm = distance.estimate_distance(info)

# 读取step_9_a4_binary_morph.jpg
img = cv2.imread("step_9_a4_binary_morph.jpg")

shape_info = shape_measure.detect_x_and_shapes(img)

print("以上为调试信息")
print("以以下信息为主")


print("=== 检测到的形状信息 ===")
shapes = shape_info.get("shapes", [])
n      = len(shapes)
print(f"形状数量: {n}")

# --- 判定条件 ---
has_complex = any(s["type"] == "complex" for s in shapes)

if n > 1 or has_complex:                         # 多形状或含 complex
    print(f"最小正方形边长: {shape_info['min_square_side_cm']:.2f} cm")
elif n == 1:                                     # 只有一个且非 complex
    s = shapes[0]
    val = s.get("side_cm") or s.get("diameter_cm")
    print(f"{s['type']} 的 x: {val:.2f} cm")
else:                                            # 没有形状
    print("未检测到形状")

print(f"测距结果 D: {distance_mm:.2f} mm")
