import shape_measure
import cv2
import test_detect_rect


if __name__ == "__main__":
    info_of_detectrec = test_detect_rect.detect_rectangles()
    image = info_of_detectrec["binary_img"]
    # image = cv2.imread("2rect.jpg")

    infor = shape_measure.detect_x_and_shapes(image)
    print("=== 检测到的形状信息 ===")


    info_text = {k: v for k, v in infor.items() if k != "square_images"}
    print(info_text)

    # 2) 如 detect_x_and_shapes 返回了裁剪后的正方形图像，则逐一保存
    if "square_images" in infor:          # 你的 detect_x_and_shapes 中新增的键
        for idx, sq_img in enumerate(infor["square_images"]):
            out_path = f"detected_square_{idx}.jpg"
            cv2.imwrite(out_path, sq_img)
            print(f"[√] 已保存裁剪正方形 {idx} → {out_path}")