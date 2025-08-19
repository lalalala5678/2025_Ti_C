import detect_with_number

target = 4  # 目标数字

side_cm = detect_with_number.detect_square_number(target)
print('以上为调试输出，以以下信息为准：')
print(f"数字 {target} 对应正方形边长: {side_cm:.2f} cm")