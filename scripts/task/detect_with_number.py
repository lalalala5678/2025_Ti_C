#!/usr/bin/env python3
# detect_square_number_lenet.py
import os
import math
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import distance
import test_detect_rect
import shape_measure

# ──────────────────────────
# ⚙️  CONFIG – 一处集中调参  ⚙️
# ──────────────────────────
CFG = {
    # ─── 目录与调试输出 ───
    "DEBUG_DIR": "debug_digits",
    # ─── 预处理裁剪参数 ───
    "SHRINK_STEP_PCT": 0.01,   # ROI 每轮向内收缩的相对短边比例
    "MIN_SIDE": 16,            # ROI 最小边长，防止裁剪到空
    "EXPAND_RATIO": 0.00,      # 命中后可选向外微扩
    # ─── CNN 模型 ───
    "MODEL_PATH": "lenet5_best.pth",
    "DEVICE": "cpu",           # 如有 GPU 改为 "cuda"
}
os.makedirs(CFG["DEBUG_DIR"], exist_ok=True)

# ╭──────────────────────────────────────────────╮
# │                LeNet-5 定义                  │
# ╰──────────────────────────────────────────────╯
class LeNet5(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 6, 5, 1, 0)
        self.conv2 = nn.Conv2d(6, 16, 5, 1, 0)
        self.fc1   = nn.Linear(16 * 4 * 4, 120)
        self.fc2   = nn.Linear(120, 84)
        self.fc3   = nn.Linear(84, 10)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2, 2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, 2, 2)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

# ╭──────────────────────────────────────────────╮
# │            预处理：图像 → 28×28               │
# ╰──────────────────────────────────────────────╯
def _shrink_to_white_majority(bin_img: np.ndarray):
    """
    等距向内收缩，直到 ROI 内白像素数占比 > 80%（经验值）。
    返回 x0,y0,x1,y1 (左闭右开) 及是否命中。
    """
    h, w = bin_img.shape
    x0 = y0 = 0
    x1, y1 = w, h
    step   = max(1, int(min(h, w) * CFG["SHRINK_STEP_PCT"]))

    while (x1 - x0) >= CFG["MIN_SIDE"] and (y1 - y0) >= CFG["MIN_SIDE"]:
        roi = bin_img[y0:y1, x0:x1]
        white = cv2.countNonZero(roi)
        if white * 4 > roi.size:        # white > 80% * area
            return x0, y0, x1, y1, True
        x0 += step; y0 += step; x1 -= step; y1 -= step
    return 0, 0, w, h, False            # 未命中 → 整图

def preprocess_28x28(src: np.ndarray, tag: str = ""):
    """
    参数:
        src : 单张数字 ROI 的灰度或彩色 np.ndarray
        tag : 调试文件名前缀
    返回:
        ten (1,1,28,28) float32 tensor
        vis 28×28 uint8 图（黑底白字）
    """
    gray = src if src.ndim == 2 else cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)

    # 保持黑底白字
    _, bin_img = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    x0, y0, x1, y1, hit = _shrink_to_white_majority(bin_img)
    if not hit:
        nz = cv2.findNonZero(bin_img)
        if nz is not None:
            x, y, w, h = cv2.boundingRect(nz)
            x0, y0, x1, y1 = x, y, x + w, y + h

    # 可选外扩
    if CFG["EXPAND_RATIO"] > 0:
        roi_w, roi_h = x1 - x0, y1 - y0
        pad_x = int(roi_w * CFG["EXPAND_RATIO"])
        pad_y = int(roi_h * CFG["EXPAND_RATIO"])
        x0 = max(0, x0 - pad_x)
        y0 = max(0, y0 - pad_y)
        x1 = min(bin_img.shape[1], x1 + pad_x)
        y1 = min(bin_img.shape[0], y1 + pad_y)

    crop = bin_img[y0:y1, x0:x1]

    # 转方形居中
    h, w = crop.shape
    side = max(h, w)
    square = np.zeros((side, side), np.uint8)
    square[(side - h) // 2:(side - h) // 2 + h,
           (side - w) // 2:(side - w) // 2 + w] = crop

    # 28×28
    vis = cv2.resize(square, (28, 28), interpolation=cv2.INTER_AREA)

    if tag:
        cv2.imwrite(os.path.join(CFG["DEBUG_DIR"], f"{tag}_28x28.png"), vis)

    ten = torch.from_numpy(vis).float().div(255.0).unsqueeze(0).unsqueeze(0)
    return ten, vis

# ╭──────────────────────────────────────────────╮
# │            工具：从 shape dict 取边长         │
# ╰──────────────────────────────────────────────╯
def _get_side_cm(shp: dict) -> float:
    if "side_cm" in shp:
        return shp["side_cm"]
    for key in ("extra", "meta", "info"):
        if key in shp and isinstance(shp[key], dict) and "side_cm" in shp[key]:
            return shp[key]["side_cm"]
    if "area" in shp:
        return round(math.sqrt(shp["area"]), 2)
    raise KeyError("shape 条目中缺少 side_cm 信息")

# ╭──────────────────────────────────────────────╮
# │           主逻辑：找目标数字的正方形          │
# ╰──────────────────────────────────────────────╯
# —— 仅加载一次模型 —— 
_DEVICE = torch.device(CFG["DEVICE"])
_MODEL  = LeNet5().to(_DEVICE)
_MODEL.load_state_dict(torch.load(CFG["MODEL_PATH"], map_location=_DEVICE))
_MODEL.eval()

@torch.no_grad()
def _predict_digit(img: np.ndarray, tag: str):
    ten, _ = preprocess_28x28(img, tag)
    logits = _MODEL(ten.to(_DEVICE))
    prob   = torch.softmax(logits, dim=1)[0]
    pred   = int(prob.argmax().item())
    conf   = float(prob[pred].item())
    return pred, conf

def detect_square_number(target_num: int) -> float:
    """
    在 A4 纸上寻找最“像” target_num 的正方形 ROI，返回其边长(cm)。
    始终返回一个结果：选取 softmax(prob)[target_num] 最大的那个 ROI。
    如果该 ROI 最终预测类别不是 target_num，会打印警告。
    """
    # ① 拍照 & 透视
    info = test_detect_rect.detect_rectangles()
    _ = distance.estimate_distance(info)

    # ② 解析形状
    a4_bin = cv2.imread("step_9_a4_binary_morph.jpg", cv2.IMREAD_GRAYSCALE)
    shape_info    = shape_measure.detect_x_and_shapes(a4_bin)
    square_imgs   = shape_info["square_images"]
    square_shapes = [s for s in shape_info["shapes"] if s["type"] == "square"]
    if not square_imgs or len(square_imgs) != len(square_shapes):
        raise RuntimeError("未找到正方形或数量不匹配。")

    # ③ 遍历所有 ROI，选取 conf_target 最大的那个
    best = None  # (side_cm, conf_target, idx, pred, conf_pred)
    for idx, img in enumerate(square_imgs):
        tag = f"square{idx}"
        ten, _ = preprocess_28x28(img, tag)

        # 推理时不跟踪梯度
        with torch.no_grad():
            logits = _MODEL(ten.to(_DEVICE))
        probs       = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
        conf_target = float(probs[target_num])
        pred        = int(probs.argmax())
        conf_pred   = float(probs[pred])
        side_cm     = _get_side_cm(square_shapes[idx])

        # 写调试日志
        with open(os.path.join(CFG["DEBUG_DIR"], f"{tag}_digit.txt"), "w") as f:
            f.write(f"pred={pred}, conf_pred={conf_pred:.4f}, "
                    f"conf_target({target_num})={conf_target:.4f}\n")

        # 更新 best
        if best is None or conf_target > best[1]:
            best = (side_cm, conf_target, idx, pred, conf_pred)

    # ④ 解包并返回
    side_cm, conf_target, idx, pred, conf_pred = best
    if pred != target_num:
        print(f"Warning: ROI #{idx} 对数字 {target_num} 的置信度最高 "
              f"(conf_target={conf_target:.4f})，"
              f"但最终预测为 {pred} (conf_pred={conf_pred:.4f})，"
              "仍返回其边长。")
    return side_cm


# ╭──────────────────────────────────────────────╮
# │                      CLI                     │
# ╰──────────────────────────────────────────────╯
def main():
    target = 0
    side_cm = detect_square_number(target)
    print(f"数字 {target} 对应正方形边长: {side_cm:.2f} cm")

if __name__ == "__main__":
    main()
