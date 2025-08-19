# 删除camera_calibration.txt文件
import os
CALIB_FILE = "camera_calibration.txt"


if os.path.exists(CALIB_FILE):
    try:
        os.remove(CALIB_FILE)
        print(f"已成功删除校准文件: {CALIB_FILE}")
    except Exception as e:
        print(f"删除校准文件失败: {e}")
else:
    print(f"校准文件不存在: {CALIB_FILE}")

