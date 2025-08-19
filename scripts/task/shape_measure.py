# load_image() & calibrate_pixels_per_cm() – 负责加载图像、裁剪黑边并计算像素/厘米比例。输出裁剪后的二值图和 pixels_per_cm 值。也可以返回黑边平均宽度（像素）供日志记录。
# 输出: 裁剪后的二值图 (例如: step_1_cropped.jpg)，黑边平均宽度(px) – 例如打印“Border average width = 80 px”。这是后续计算尺寸的基础。
# remove_inner_holes() – 将图形内部的白色噪点或数字填充为黑色。输入为二值图，输出为修正后的二值图。
# 输出: 修正后的二值图 (例如: step_2_filled_holes.jpg)，可以保存对比以确保内部空洞已消除。
# find_and_approx_contours() – 执行轮廓检测和多边形近似。返回每个轮廓的近似多边形点集列表。
# 输出: 在原图上绘制轮廓近似结果的图 (例如: step_3_contours.jpg)，标注每个形状类型，便于人工核对识别情况。
# classify_shapes(polygons) – 遍历多边形，根据顶点数和形状特征分类（如三角形、正方形、待定圆/重叠），并计算基础面积（cm方）。返回分类结果列表，包括形状类型和面积。
# 输出: 打印初步识别的形状及面积（cm）
# filter_shapes() – 根据尺寸要求筛除不合理的形状。将过滤后的有效形状列表和轮廓返回，并将需要进一步处理的标记出来（例如圆和重叠正方形）。
# 输出: 打印筛选结果，例如“Filtered out 1 small contour; remaining: 1 triangle, 2 squares, 1 complex shape”。
# detect_circles_and_refine(image, shapes) – 对于标记为可能圆形的，在图像上应用霍夫圆检测并精细边缘拟合，确认圆形并获取精确直径。更新对应形状的尺寸（厘米）。
# 输出: 在图像上绘制检测到的圆轮廓 (例如: step_4_circles.jpg)，并标注直径。打印圆的直径数值。
# approximate_shapes() – 对于标记为三角形和正方形和重叠正方形的图形进行理想化处理，及将其轮廓的边长都绘制成一样长，确保每个拐角都为60度或者90度等
# 输出: 在图像上绘制理想化后的形状 (例如: step_5_approx_shapes.jpg)，并标注每个形状的边长。打印每个形状的边长数值。
# separate_overlapping_squares(image, shape) – 针对每个标记为重叠正方形的复杂轮廓，执行直线检测和角点分析，将其拆分为独立正方形。
# 返回分离出的每个正方形的尺寸。

# 输出: 绘制分离结果图 (例如: step_5_overlap_sep.jpg)，用不同颜色框出各正方形。打印每个分离出的正方形边长。
# main() – 综合以上步骤：读取图像 -> 去除边框 -> 填充孔洞 -> 轮廓近似 -> 形状分类 -> 筛选 -> 进一步圆检测 -> 重叠分割 -> 输出最终尺寸结果。主函数汇总各结果保存或打印，例如以JSON格式输出检测信息字典。


import test_detect_rect
import cv2
import numpy as np
from typing import List, Dict, Union,Tuple
import random
import math
import itertools
from collections import defaultdict
import json




# 定义A4纸实际尺寸 (毫米)
A4_WIDTH_MM = 210.0   # A4宽度 21.0 cm
A4_HEIGHT_MM = 297.0  # A4长度 29.7 cm

binary = None  # 二值图像变量

Poly = np.ndarray
ContourInfo = Dict[str, object]
InputList = List[Union[Poly, ContourInfo]]

square_offset = 0.3
triangle_offset = 0.4






def load_image(image):
    """加载图像并裁剪黑边"""

    if image is None:
        raise RuntimeError("无法加载图像，请检查文件路径")

    # 输出图像大小
    height, width = image.shape[:2]

    # 输出图像高宽比例
    aspect_ratio =height/ width 

    # 储存一像素定义的毫米值,高精度
    pixels_per_mm = height / A4_HEIGHT_MM

    # 将图像向内裁剪2.2厘米
    crop_height = int(22 * pixels_per_mm)  # 2 cm to pixels
    crop_width = int(22 * pixels_per_mm)   # 2 cm to pixels
    cropped_image = image[crop_height:-crop_height, crop_width:-crop_width]

    return cropped_image , pixels_per_mm


def remove_inner_holes(img: np.ndarray) -> np.ndarray:
    """
    适用于【白色背景 + 黑色图案】的图像预处理：
        BGR / 灰度 → Otsu 二值(取反) → 闭运算填孔

    返回
    ----
    filled : 8-bit 单通道二值图，黑=0，白=255
    """
    # ① 灰度化
    gray = img if img.ndim == 2 else cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ② Otsu　二值化（反转，使黑图形 → 白前景）
    _, binary = cv2.threshold(
        gray, 0, 255,
        cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )

    # ③ 闭运算填孔
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    filled = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

    return filled



def find_and_approx_contours(
    binary_img: np.ndarray,
    *,
    approx_ratio: float = 0.02,
    min_area_px: int = 50,
    sort_by_area: bool = True
) -> List[Dict]:
    """
    从单通道二值图中提取轮廓并进行多边形近似，返回包含轮廓信息的字典列表。

    Parameters
    ----------
    binary_img : np.ndarray
        8-bit 单通道二值图像（值应为 0 或 255）。
    approx_ratio : float, optional
        多边形近似精度与轮廓周长的比例，默认 0.02。
    min_area_px : int, optional
        仅保留面积 ≥ 此阈值的轮廓，默认 50。
    sort_by_area : bool, optional
        是否按面积从大到小排序并重新编号 id，默认 True。

    Returns
    -------
    contours_info : list[dict]
        每个元素示例：
        {
            "id"      : int,          # 唯一编号
            "contour" : np.ndarray,   # 原始轮廓 (Nx1x2)
            "approx"  : np.ndarray,   # 近似多边形 (Mx1x2)
            "area_px" : float         # 轮廓面积 (像素)
        }
    """
    if binary_img.ndim != 2 or binary_img.dtype != np.uint8:
        raise ValueError("binary_img 必须是 8-bit 单通道图像 (uint8)。")

    # ① 提取外层轮廓
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # ② 过滤并封装信息
    contours_info: List[Dict] = []
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area_px:
            continue

        epsilon = max(2.0, 0.1 * cv2.arcLength(cnt, True))  # 先按周长 0.5% 计算，再确保 ≥ 2 像素


        approx  = cv2.approxPolyDP(cnt, epsilon, True)

        contours_info.append({
            "contour": cnt,
            "approx" : approx,
            "area_px": area
        })

    # ③ 可选排序并编号
    if sort_by_area:
        contours_info.sort(key=lambda d: d["area_px"], reverse=True)

    for idx, info in enumerate(contours_info):
        info["id"] = idx

    return contours_info



def classify_shapes(items: InputList, pixels_per_mm: float) -> List[Dict]:
    """
    对轮廓进行分类并计算物理面积/尺寸。
    兼容两种输入：
      1) 顶点数组列表 (polygons): [np.ndarray(Mx1x2 或 Mx2), ...]  → id 为列表索引
      2) 轮廓信息列表 (contours_info): [{"id":int, "approx":np.ndarray, "area_px":float?, ...}, ...]
         → id 取其中的 "id"，多边形优先用 "approx"，没有则用 "contour"。

    返回: [{"id", "type", "area_px", "area_cm2", "extra"}, ...]
    """
    shapes: List[Dict] = []

    # 像素 ↔ cm 换算
    px_per_cm  = pixels_per_mm * 10.0
    px2_to_cm2 = (1.0 / px_per_cm) ** 2

    for idx, item in enumerate(items):
        # ---- 解析输入，得到 (cid, poly, area_px) ----
        if isinstance(item, dict):
            cid  = int(item.get("id", idx))
            poly = item.get("approx", item.get("contour", None))
            if poly is None:
                # 没有有效顶点数据，跳过
                continue
            poly = np.asarray(poly)
            area_px = int(item.get("area_px", cv2.contourArea(poly)))
        else:
            # 直接是顶点数组
            poly = np.asarray(item)
            cid  = idx
            area_px = int(cv2.contourArea(poly))

        # 统一顶点形状 (Mx1x2)
        if poly.ndim == 2 and poly.shape[1] == 2:
            poly = poly.reshape(-1, 1, 2)

        num_v = len(poly)
        area_cm2 = area_px * px2_to_cm2

        vertices_px = poly.reshape(-1, 2).astype(int).tolist() 

        shape_type = "complex"
        extra: Dict = {}

        # ====== 三角形 ======
        if num_v == 3:
            shape_type = "triangle"
            # 三边长度（cm）
            sides_px = [
                float(np.linalg.norm(poly[(i + 1) % 3][0] - poly[i][0]))
                for i in range(3)
            ]
            extra["sides_cm"] = [round(s / px_per_cm, 2) for s in sides_px]

        # ====== 四边形：尝试正方形/矩形 ======
        elif num_v == 4:
            # 用最小外接矩形（旋转不敏感）
            rect = cv2.minAreaRect(poly)
            (w, h) = rect[1]
            if w == 0 or h == 0:
                ratio = 999.0
            else:
                ratio = max(w, h) / min(w, h)

            # 近似判定：宽高相近 → square，否则仍置为 complex
            if ratio < 1.15:
                shape_type = "square"
                side_cm = round(((w + h) * 0.5) / px_per_cm, 2)
                extra["side_cm"] = side_cm
            else:
                extra["ratio"] = round(ratio, 2)

        # ====== 顶点多：尝试识别圆 ======
        else:
            if num_v > 6:
                (xc, yc), radius = cv2.minEnclosingCircle(poly)
                circle_area_px   = float(np.pi * radius * radius)
                fill_ratio       = (area_px / circle_area_px) if circle_area_px > 0 else 0.0

                if 0.90 < fill_ratio < 1.20:
                    shape_type = "circle"
                    extra["diameter_cm"] = round((2 * radius) / px_per_cm, 2)

            # 未识别则补充凸包面积信息
            if shape_type == "complex":
                hull = cv2.convexHull(poly)
                extra["convex_area_cm2"] = round(cv2.contourArea(hull) * px2_to_cm2, 2)

        shapes.append({
            "id"       : cid,
            "type"     : shape_type,
            "area_px"  : area_px,
            "area_cm2" : round(area_cm2, 2),
            "vertices" : vertices_px,         # ← 新增字段
            "extra"    : extra
        })
        # 输出顶点坐标

        print(f"Shape {cid}: Type={shape_type}, Area={area_cm2:.2f} cm², Vertices={vertices_px}")




    return shapes




def filter_shapes(
    shapes: List[Dict],
    approx_polygons: List[np.ndarray],
    pixels_per_mm: float,                 # ← 新增
    *,
    min_area_cm2: float = 25
) -> List[Dict]:
    """
    过滤无效轮廓，并在此处直接给圆形计算直径；
    所有形状一律设 needs_refine = False。
    """
    removed_cnt  = 0
    valid_shapes = []

    px_per_cm = pixels_per_mm * 10.0      # 1 cm 对应的像素数

    for shape in shapes:
        # ① 面积过滤
        if shape["area_cm2"] < min_area_cm2:
            removed_cnt += 1
            continue

        sid  = shape["id"]
        poly = approx_polygons[sid]

        # ② 圆形：重新精算直径（像素 → 厘米）
        if shape["type"] == "circle":
            (xc, yc), radius = cv2.minEnclosingCircle(poly)
            diameter_cm = round((2 * radius) / px_per_cm, 2)
            shape.setdefault("extra", {})["diameter_cm"] = diameter_cm

        # ③ 无论什么形状，都不再要求精修
        shape["needs_refine"] = False

        valid_shapes.append(shape)

    print(
        f"Filtered out {removed_cnt} small contour(s); "
        f"remaining: {len(valid_shapes)} shape(s), "
        f"0 marked for refinement."
    )
    return valid_shapes





# ---------- 1. 函数实现 --------------------------------------------------------
def detect_circles_and_refine(
    gray_img: np.ndarray,
    shapes: List[Dict],
    approx_polygons: List[np.ndarray],
    pixels_per_mm: float,
    *,
    min_circle_votes: int = 90,
    debug_draw: bool = True,
    debug_prefix: str = "step_4_"
) -> List[Dict]:
    """
    对 shapes 中标记 needs_refine=True 的轮廓：
      先尝试霍夫圆检测；若成功 → 更新为圆并给直径；
      否则尝试分解为多个正方形组合。返回更新后的 shapes 列表。

    Parameters
    ----------
    gray_img : np.ndarray
        原图的灰度 (8-bit)。在此基础上做霍夫圆检测。
    shapes : list[dict]
        filter_shapes 返回的列表（含 needs_refine）。
    approx_polygons : list[np.ndarray]
        与 shapes id 对应的近似多边形，用于提 ROI。
    pixels_per_mm : float
        像素/毫米比例，用于单位换算。
    min_circle_votes : int
        霍夫圆检测的 accumulator 阈值 (param2)。
    debug_draw : bool
        是否绘制调试图像到磁盘。
    debug_prefix : str
        绘制文件名前缀。

    Returns
    -------
    shapes : list[dict]
        更新后的列表。圆形→type 改为 'circle' 并添加直径，
        否则 type='complex' 并给每个子方形边长。
    """
    # 工作副本，避免直接改原灰度
    dbg_bgr = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR) if debug_draw else None

    px_per_cm = pixels_per_mm * 10.0

    for shp in shapes:
        if not shp.get("needs_refine"):
            continue          # 无需细分

        sid  = shp["id"]
        poly = approx_polygons[sid]
        x, y, w, h = cv2.boundingRect(poly)

        # ---- ① 取 ROI 并做霍夫圆检测 ----
        roi = gray_img[y:y+h, x:x+w]
        roi_blur = cv2.medianBlur(roi, 5)

        circles = cv2.HoughCircles(
            roi_blur,
            cv2.HOUGH_GRADIENT,
            dp=1.2,
            minDist=min(w, h) * 0.5,
            param1=80,
            param2=min_circle_votes,
            minRadius=int(min(w, h) * 0.05),
            maxRadius=int(min(w, h) * 0.6)
        )

        if circles is not None:
            # 取评分最高的第 1 个圆
            c   = circles[0][0]
            cx, cy, r = int(c[0]), int(c[1]), int(c[2])

            # 更新形状信息
            shp["type"] = "circle"
            shp["extra"] = {
                "diameter_cm": round((2 * r) / px_per_cm, 2),
                "center_px" : (x+cx, y+cy)
            }
            shp["needs_refine"] = False

            if debug_draw:
                cv2.circle(dbg_bgr, (x+cx, y+cy), r, (0, 255, 0), 2)
                cv2.putText(dbg_bgr, f"id{sid}", (x, y-5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,255,0), 1)
            continue   # 成功识别为圆 → 下一 shape

        # ---- ② 若未识别圆 → 尝试拆分为多个正方形 ----
        # 在 ROI 内做二值 & 查找子轮廓
        _, roi_bin = cv2.threshold(roi, 0, 255,
                                   cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        sub_contours, _ = cv2.findContours(
            roi_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        squares_cm = []
        for cnt in sub_contours:
            eps   = 0.02 * cv2.arcLength(cnt, True)
            appr  = cv2.approxPolyDP(cnt, eps, True)
            if len(appr) == 4 and cv2.contourArea(appr) > 100:
                bx, by, bw, bh = cv2.boundingRect(appr)
                side_cm = round(((bw + bh) * 0.5) / px_per_cm, 2)
                squares_cm.append(side_cm)
                if debug_draw:
                    cv2.rectangle(dbg_bgr, (x+bx, y+by), (x+bx+bw, y+by+bh),
                                  (255, 0, 0), 1)

        if squares_cm:
            shp["type"] = "complex"
            shp["extra"] = {"sides_cm": squares_cm}
            shp["needs_refine"] = False

    # 保存调试图
    if debug_draw and dbg_bgr is not None:
        cv2.imwrite(f"{debug_prefix}refined.jpg", dbg_bgr)

    return shapes



def approximate_shapes(
    shapes: List[Dict],
    approx_polygons: List[np.ndarray],
    pixels_per_mm: float,
    base_img: np.ndarray,
    out_path: str = "step_5_approx_shapes.jpg"
) -> None:
    """
    将三角形/正方形(含组合)理想化为等边三角形或正方形，并绘制到图像。

    Parameters
    ----------
    shapes : list[dict]
        filter_shapes 或 detect_circles_and_refine 之后的形状列表
    approx_polygons : list[np.ndarray]
        与 shapes 的 id 对应的多边形顶点
    pixels_per_mm : float
        像素 / 毫米比例
    base_img : np.ndarray
        用于绘制的彩色图像 (BGR)
    out_path : str
        保存结果的文件名
    """
    img = base_img.copy()
    px_per_cm = pixels_per_mm * 10.0
    font = cv2.FONT_HERSHEY_SIMPLEX

    for shp in shapes:
        if shp["type"] not in {"triangle", "square", "complex"}:
            continue

        sid  = shp["id"]
        poly = approx_polygons[sid].reshape(-1, 2).astype(np.float32)

        if shp["type"] == "triangle":
            # === 理想等边三角形 ===
            # 边长 (cm) 取三边均值; 若没有 sides_cm, 从像素算
            if "sides_cm" in shp["extra"]:
                side_cm = sum(shp["extra"]["sides_cm"]) / 3.0
            else:
                sides_px = [np.linalg.norm(poly[(i+1)%3] - poly[i])
                            for i in range(3)]
                side_cm = (sum(sides_px) / 3.0) / px_per_cm
            side_px = side_cm * px_per_cm

            # 以质心为中心，绘制等边三角形，顶点朝上
            cx, cy = poly.mean(axis=0)
            h_px = side_px * math.sqrt(3) / 2      # 高
            pts = np.array([
                [cx,            cy - 2/3 * h_px],
                [cx - side_px/2, cy + 1/3 * h_px],
                [cx + side_px/2, cy + 1/3 * h_px]
            ], dtype=np.int32).reshape(-1,1,2)

            cv2.polylines(img, [pts], True, (0, 255, 255), 2)
            cv2.putText(img, f"{side_cm:.2f}cm", (int(cx), int(cy)),
                        font, 0.5, (0,255,255), 1)
            print(f"[ideal] id={sid} triangle side = {side_cm:.2f} cm")

        elif shp["type"] in {"square", "complex"}:
            # === 理想正方形 ===
            rect  = cv2.minAreaRect(poly)          # ((cx,cy),(w,h),theta)
            (cx, cy), (w, h), angle = rect
            side_px = (w + h) * 0.5
            side_cm = side_px / px_per_cm

            # 生成正方形四点
            sq_rect = ((cx, cy), (side_px, side_px), angle)
            box = cv2.boxPoints(sq_rect).astype(int).reshape(-1,1,2)

            color = (255, 0, 255) if shp["type"] == "square" else (255,128,0)
            cv2.polylines(img, [box], True, color, 2)
            cv2.putText(img, f"{side_cm:.2f}cm",
                        (int(cx), int(cy)), font, 0.5, color, 1)

            print(f"[ideal] id={sid} {shp['type']} side = {side_cm:.2f} cm")

            # 若 complex, 还打印组合里的各子方形边长
            if shp["type"] == "complex" and "sides_cm" in shp["extra"]:
                print(f"        sub-squares: {shp['extra']['sides_cm']} cm")

    cv2.imwrite(out_path, img)
    print(f"=> 理想化图形已保存: {out_path}")





def is_square(quad, threshold=0.05):
    """判断给定四个点组成的四边形是否为正方形"""
    pts = np.array(quad)

    # 计算所有边长
    dists = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
    mean_dist = np.mean(dists)

    # 判断所有边长是否接近
    if np.any(np.abs(dists - mean_dist) > mean_dist * threshold):
        return False

    # 判断对角线长度是否相似
    diag1 = np.linalg.norm(pts[0] - pts[2])
    diag2 = np.linalg.norm(pts[1] - pts[3])

    if np.abs(diag1 - diag2) > mean_dist * threshold:
        return False

    return True





def separate_overlapping_squares(
    image: np.ndarray,
    pts: List[List[int]] | List[Tuple[int, int]],
    segments: List[Dict[str, float | int]],
    *,
    ring_radius: int = 5,          # 角点环形邻域半径（像素）
    ring_thickness: int = 2,       # 环形邻域厚度（像素）
    save_path: str = "step_5_overlap_sep.jpg",
    use_otsu: bool = True ,         # 是否用大津阈值生成黑白图
    pixels_per_mm
):
    """
    根据角点周围黑白像素占比，判定真/假角点；据此将 segments 标记为真/假向量；
    返回所有“真向量”的最小长度（像素）。

    参数
    ----
    image:    BGR 彩色图（会用于统计与可视化）
    pts:      顶点列表（顺序与轮廓一致），例如 [[x0,y0], [x1,y1], ...]
    segments: 线段列表，每项包含 x1,y1,x2,y2,length, contour_id, edge_index 等

    返回
    ----
    squares: float | None
        “真向量”的最小长度（像素）。若不存在真向量则返回 None。
    """
    # ---- 1) 准备灰度/二值图，用于黑白统计 ----
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if use_otsu:
        # Otsu 自动阈值（黑=0，白=255）
        _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    else:
        # 固定阈值（按需改）
        _, bin_img = cv2.threshold(gray, 128, 255, cv2.THRESH_BINARY)

    H, W = gray.shape[:2]

    # ---- 2) 定义对单点进行“环形邻域黑白统计”的函数 ----
    def is_true_corner(x: int, y: int) -> bool:
        # 在空白掩膜上画一个环
        mask = np.zeros((H, W), dtype=np.uint8)
        cv2.circle(mask, (int(x), int(y)), ring_radius, 255, ring_thickness)
        roi_vals = bin_img[mask == 255]
        if roi_vals.size == 0:
            return False  # 极端边界情况：环完全超出图像
        # 黑=0，白=255
        num_black = int((roi_vals == 0).sum())
        num_white = int((roi_vals == 255).sum())
        return num_black < num_white

    # ---- 3) 判断每个角点真/假 ----
    pts_arr = np.asarray(pts, dtype=int)
    corner_truth: Dict[Tuple[int, int], bool] = {}
    for (x, y) in pts_arr:
        truth = is_true_corner(int(x), int(y))
        corner_truth[(int(x), int(y))] = truth

    # ---- 4) 遍历 segments，按端点真/假角点标记真/假向量 ----
    true_segments = []
    false_segments = []

    def endpoint_truth(x: int, y: int) -> bool:
        key = (int(x), int(y))
        if key in corner_truth:
            return corner_truth[key]
        # 容错：若 seg 端点与 pts 不完全一致，直接用端点再判一次
        return is_true_corner(int(x), int(y))

    for seg in segments:
        x1, y1 = int(seg["x1"]), int(seg["y1"])
        x2, y2 = int(seg["x2"]), int(seg["y2"])
        t1 = endpoint_truth(x1, y1)
        t2 = endpoint_truth(x2, y2)

        # 规则：两端都是真角点 ⇒ 真向量；否则为假向量
        is_true = (t1 and t2)

        seg_entry = {
            "x1": x1, "y1": y1,
            "x2": x2, "y2": y2,
            "length": float(seg.get("length", np.hypot(x2 - x1, y2 - y1))),
            "is_true": is_true
        }
        if is_true:
            true_segments.append(seg_entry)
        else:
            false_segments.append(seg_entry)



    # -------------------------------------------
    # 5) 计算真向量的最小长度（像素）
    #    仅保留 ≥5.5 cm 的真向量
    # -------------------------------------------
    # ① 将 5.5 cm 转为像素阈值

    MIN_VEC_LEN_PX = 5.5 * pixels_per_mm * 10      # px_per_cm 必须已定义为全局



    # ② 过滤过短的真向量
    true_segments = [s for s in true_segments if s["length"] >= MIN_VEC_LEN_PX]

    # ③ 根据过滤后的真向量初始化 min_len
    min_len = min((s["length"] for s in true_segments), default=None)

    # -------------------------------------------
    # 6) 孤立真角点两两连线 → valid_pairs
    #    仍然过滤掉长度 < 5.5 cm 的连线
    # -------------------------------------------
    true_endpoints = {(s["x1"], s["y1"]) for s in true_segments} | \
                     {(s["x2"], s["y2"]) for s in true_segments}
    lonely_true = [pt for pt, ok in corner_truth.items()
                   if ok and pt not in true_endpoints]

    valid_pairs = []
    for (x1, y1), (x2, y2) in itertools.combinations(lonely_true, 2):
        # 沿直线均匀采样（1 px 步长）
        n_steps = int(max(abs(x1 - x2), abs(y1 - y2))) or 1
        xs = np.linspace(x1, x2, n_steps, dtype=np.int32)
        ys = np.linspace(y1, y2, n_steps, dtype=np.int32)
        vals = bin_img[ys, xs]        # 0=黑, 255=白

        # 保留：黑像素 ≥ 白像素，且连线长度 ≥5.5 cm
        seg_len = math.hypot(x1 - x2, y1 - y2) / math.sqrt(2)
        if (vals == 0).sum() >= (vals == 255).sum() and seg_len >= MIN_VEC_LEN_PX:
            valid_pairs.append(((x1, y1), (x2, y2)))

    # ④ 用 valid_pairs 更新 min_len
    cand = [
        math.hypot(p1[0] - p2[0], p1[1] - p2[1]) / math.sqrt(2)
        for p1, p2 in valid_pairs
    ]
    if cand:
        min_len = min(cand) if min_len is None else min(min_len, min(cand))


    


    # ---- 6) 可视化：真向量(绿)，假向量(红)；真角点(绿点)，假角点(红点) ----
    vis = image.copy()

    # 线段
    for s in false_segments:
        cv2.line(vis, (s["x1"], s["y1"]), (s["x2"], s["y2"]), (0, 0, 255), 2)   # 红
    for s in true_segments:
        cv2.line(vis, (s["x1"], s["y1"]), (s["x2"], s["y2"]), (0, 255, 0), 2)   # 绿

    # ---------- 6) 仅绘制通过过滤的蓝线 ----------
    for (x1, y1), (x2, y2) in valid_pairs:
        cv2.line(vis, (x1, y1), (x2, y2), (255, 0, 0), 1)   # 蓝色


    # 角点
    for (x, y), truth in corner_truth.items():
        color = (0, 255, 0) if truth else (0, 0, 255)
        cv2.circle(vis, (x, y), 3, color, -1)

    # 标注最小真向量长度
    if min_len is not None:
        txt = f"min true segment = {min_len:.2f}px"
        cv2.putText(vis, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    else:
        cv2.putText(vis, "no true segments", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)

    cv2.imwrite(save_path, vis)

    # 按你的接口名返回（这里把最小真向量长度作为“最小正方形边长(像素)”）
    squares = min_len
    return squares


    

    
    



def detect_x_and_shapes(image):
    segments = []  # 用于保存所有线段端点等信息，用于正方形组合近似
    square_crops = []    # 存放裁剪出的各正方形子图 (BGR)



    image, pixels_per_mm = load_image(image)
    # 打印image
    cv2.imwrite("step_0_original.jpg", image)
    # 若现在是单通道（灰度 / 二值），升成 3 通道，后续绘制与 cvtColor 才不会报错
    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # 打印图像信息
    height, width = image.shape[:2]
    print(f"图像大小: {width}x{height} px, 高宽比: {height/width:.2f}, 像素/毫米: {pixels_per_mm:.4f}")
    # 储存裁剪后的图像
    cv2.imwrite("step_1_cropped.jpg", image)

    # 填充内部孔洞
    filled_image = remove_inner_holes(image)

    cv2.imwrite("step_2_filled_holes.jpg", filled_image)

    # 检测轮廓并近似多边形
    # 检测 + 近似
    contours_info = find_and_approx_contours(filled_image)




    print(f"检测到 {len(contours_info)} 个轮廓")

    for info in contours_info:
        cid   = info["id"]
        approx = info["approx"]          # ← 真正的多边形顶点 ndarray
        pts = approx.reshape(-1, 2).astype(int)  # 兼容 (N,1,2) / (N,2)


        n = len(pts)
        if n >= 2:
            for i in range(n):
                p1 = pts[i]
                p2 = pts[(i + 1) % n]    # 闭合
                length = float(np.linalg.norm(p2 - p1))
                segments.append({
                    "contour_id": cid,
                    "edge_index": i,
                    "x1": int(p1[0]), "y1": int(p1[1]),
                    "x2": int(p2[0]), "y2": int(p2[1]),
                    "length": length
                })

        print(f"轮廓 {cid}: 顶点数 = {len(approx)}")

        cv2.polylines(image, [approx], True, (0, 255, 0), 2)

    cv2.imwrite("step_3_contours.jpg", image)

    # 后面要做分类：
    polygons = [info["approx"] for info in contours_info]
    shapes   = classify_shapes(polygons, pixels_per_mm)


    # 分类形状
    shapes = classify_shapes(polygons, pixels_per_mm)
    print("=== 形状分类结果 ===")
    for shape in shapes:
        print(f"类型: {shape['type']}, 面积: {shape['area_cm2']} cm², 额外信息: {shape['extra']}")

        # 形状分类
    shapes = classify_shapes(contours_info, pixels_per_mm)

    # 过滤 + 标记
    valid_shapes = filter_shapes(shapes, [info["approx"] for info in contours_info], pixels_per_mm)

    print("=== 过滤后形状 ===")
    for s in valid_shapes:
        flag = "★" if s["needs_refine"] else " "
        print(f"{flag} id={s['id']:<2} type={s['type']:<8} area={s['area_cm2']:.2f} cm²   extra={s['extra']}")



        # shapes 已经过 filter_shapes
        valid_shapes = filter_shapes(shapes, [info["approx"] for info in contours_info], pixels_per_mm)

        # 灰度图供圆检测
        gray_for_hough = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # 进一步细分
        refined_shapes = detect_circles_and_refine(
            gray_for_hough,
            valid_shapes,
            [info["approx"] for info in contours_info],
            pixels_per_mm
        )

        print("=== 细化后形状 ===")
        for s in refined_shapes:
            print(f"id={s['id']} type={s['type']:12} area={s['area_cm2']:.2f} cm² extra={s['extra']}")


    # ... 经过 detect_circles_and_refine 得到 refined_shapes ...



     # -----------------------------------
    # ⑤ 已完成 detect_circles_and_refine → refined_shapes
    # -----------------------------------

    # 若segments不为0，将segments绘制到图片上后输出
    if segments:
        for seg in segments:
            cv2.line(image, (seg["x1"], seg["y1"]), (seg["x2"], seg["y2"]),
                     (255, 0, 0), 1)
        cv2.imwrite("step_4_segments.jpg", image)

    pts = info["approx"].reshape(-1, 2).astype(int).tolist()  # 这本身就是 9 个顶点，顺序和多边形一致
    print(len(pts), pts)

    s_min = separate_overlapping_squares(image, pts, segments,
                                         pixels_per_mm=pixels_per_mm)
    
    
    if s_min is not None:
        px_per_cm = pixels_per_mm * 10.0
        side_cm = s_min / px_per_cm
        print(f"最小正方形边长 ≈ {side_cm:.2f} cm")

    # 返回形状和最小正方形边长/正方形边长/等边三角形边长/圆形直径
     # ① 计算全局最小方形边长（cm）
    px_per_cm = pixels_per_mm * 10.0
    min_square_cm = round(s_min / px_per_cm + 0.5, 2) if s_min is not None else None

    # ② 提取每个形状的关键尺寸
    shape_summaries = []
    for s in refined_shapes:
        item = {
            "id": s["id"],
            "type": s["type"],
            "area_cm2": s["area_cm2"]
        }

        if s["type"] == "square":
            item["side_cm"] = s["extra"].get("side_cm") + square_offset
        elif s["type"] == "triangle":
            # 取等边三角形边长（平均值）
            if "sides_cm" in s["extra"]:
                item["side_cm"] = round(sum(s["extra"]["sides_cm"] ) / 3.0 + triangle_offset , 2)
        elif s["type"] == "circle":
            item["diameter_cm"] = s["extra"].get("diameter_cm")
        elif s["type"] == "complex":
            # 可能是重叠正方形：保存拆分出的子正方形边长
            if "sides_cm" in s["extra"]:
                item["sub_square_sides_cm"] = s["extra"]["sides_cm"] 

        shape_summaries.append(item)


        # === 额外：若是 square，则裁剪原图对应区域并保存到 square_crops ===
    for s in refined_shapes:
        if s["type"] != "square":
            continue
        sid = s["id"]
        # 取该形状的近似多边形顶点
        approx = contours_info[sid]["approx"]
        x, y, w, h = cv2.boundingRect(approx)          # 简单矩形包络
        crop = image[y:y+h, x:x+w].copy()              # 裁剪并拷贝
        square_crops.append(crop)
        cv2.imwrite(f"step_square_{sid}.jpg", crop)    # 可选：落盘调试


    # ③ 组装总摘要
    summary = {
        "min_square_side_cm": min_square_cm,
        "shapes": shape_summaries,
        "square_images": square_crops       # ← 新增，类型为 List[np.ndarray]
    }


    # ④ 打印 JSON 便于人工核对 / 日志
    print("\n=== JSON Summary ===")


    return summary





def main():
    image = cv2.imread("example_image.jpg")  # 替换为实际图像路径
    detect_x_and_shapes(image)






        
    




if __name__ == "__main__":
    
    main()
    
    
