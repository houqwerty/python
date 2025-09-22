import cv2
import numpy as np
import matplotlib.pyplot as plt

# 1. 根据 cameraParams 数据定义相机参数
# 相机内参矩阵 (Camera Matrix)
K = np.array([[1680.1, 0.0, 662.7589],
              [0.0, 1680.5, 340.5997],
              [0.0, 0.0, 1.0]])

# 畸变系数 (Distortion Coefficients) [k1, k2, p1, p2]
dist_coeffs = np.array([-0.0851, 0.3350, 0.0, 0.0])

# 图像尺寸 (height, width)
# 注意：MATLAB 是 [rows, cols]，OpenCV 通常使用 (width, height)
# 这里我们直接从图像读取，所以不需要预设
# image_size = (1280, 720)

# 2. 读取存在畸变的原始图像
# --- 请将这里替换成您的图片文件名 ---
image_path = r'E:\projects\python\tools\test_50ms_5000\event_frame_942.png'
distorted_image = cv2.imread(image_path)

# 检查图像是否成功加载
if distorted_image is None:
    print(f"错误：无法读取图像，请检查文件路径：{image_path}")
else:
    # 将 BGR 图像（OpenCV 默认）转换为 RGB（Matplotlib 默认）以便正确显示
    distorted_image_rgb = cv2.cvtColor(distorted_image, cv2.COLOR_BGR2RGB)

    # 3. 使用 cv2.undistort() 函数进行校正
    undistorted_image = cv2.undistort(distorted_image, K, dist_coeffs, None, None)
    undistorted_image_rgb = cv2.cvtColor(undistorted_image, cv2.COLOR_BGR2RGB)
    cv2.imwrite("test.png", distorted_image)
    # 4. 显示原始图像和校正后图像的对比
    # plt.figure(figsize=(15, 6))
    #
    # plt.subplot(1, 2, 1)
    # plt.imshow(distorted_image_rgb)
    # plt.title('原始畸变图像 (Original Distorted Image)')
    # plt.axis('off')
    #
    # plt.subplot(1, 2, 2)
    # plt.imshow(undistorted_image_rgb)
    # plt.title('校正后图像 (Undistorted Image)')
    # plt.axis('off')
    #
    # plt.tight_layout()
    # plt.savefig('test.')
    # plt.show()