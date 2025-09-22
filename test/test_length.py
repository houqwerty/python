import numpy as np
import cv2

def calculate_ball_position(K, ball_diameter_m, center_x, center_y, radius_pixels):
    """
    计算乒乓球在相机坐标系中的3D位置。

    参数:
        K: 相机内参矩阵 (3x3 numpy数组)
        ball_diameter_m: 乒乓球的真实直径（米）
        center_x: 球心在图像中的x像素坐标
        center_y: 球心在图像中的y像素坐标
        radius_pixels: 乒乓球在图像中的半径（像素）

    返回:
        X, Y, Z: 乒乓球在相机坐标系中的坐标（米）
    """
    # 提取内参
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]

    # 计算平均焦距（像素单位）
    f_avg = (fx + fy) / 2.0

    # 图像中乒乓球的直径（像素）
    d_pixels = 2 * radius_pixels

    # 估算距离 Z（米）
    Z = (f_avg * ball_diameter_m) / d_pixels

    # 计算 X 和 Y（米）
    X = Z * (center_x - cx) / fx
    Y = Z * (center_y - cy) / fy

    return X, Y, Z


# 相机内参矩阵
K = np.array([[1680.1, 0.0, 662.7589],
              [0.0, 1680.5, 340.5997],
              [0.0, 0.0, 1.0]])

# 乒乓球真实直径（米）
ball_diameter_m = 0.045  # 45 mm = 0.045 m
[x,y,r] = [562, 340, 9]
image = cv2.imread(r"E:\projects\python\tools\test_50ms_5000\event_frame_1414.png")
output = image.copy()
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
gray_blurred = cv2.GaussianBlur(gray, (5, 5), 2)
cv2.circle(output, (x, y), r, (255, 0, 255), 4)
cv2.circle(output, (x, y), 2, (0, 0, 255), 3)
cv2.imshow("output", output)
key = cv2.waitKey(0)
# 计算位置
X, Y, Z = calculate_ball_position(K, ball_diameter_m, x, y, r)
print(f"乒乓球在相机坐标系中的位置 (X, Y, Z) = ({X:.3f} m, {Y:.3f} m, {Z:.3f} m)")