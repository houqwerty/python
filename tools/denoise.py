import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
import os
from tqdm import tqdm
def denoise_image(image, method='nlm', strength=10):
    """
    对输入的图像进行去噪处理。

    Args:
        image (np.ndarray): 输入的图像（OpenCV BGR 格式或灰度图）。
        method (str): 使用的去噪方法。可选值:
                        'nlm' - 非局部均值去噪 (Non-Local Means)，对高斯噪声效果好，能较好保留细节。
                        'gaussian' - 高斯模糊，速度快，适用于一般平滑。
                        'median' - 中值滤波，对椒盐噪声效果极佳。
        strength (int or float): 去噪强度。
                                 - 对于 'nlm'，建议范围 5-20。值越大，去噪越强，但可能模糊细节。
                                 - 对于 'gaussian'，必须是奇数，代表核大小 (e.g., 3, 5, 7)。
                                 - 对于 'median'，必须是大于1的奇数，代表核大小 (e.g., 3, 5, 7)。

    Returns:
        np.ndarray: 去噪后的图像。
    """
    # print(f"正在使用 '{method}' 方法进行去噪，强度为 {strength}...")

    if method == 'nlm':
        # 非局部均值去噪
        # h: 决定滤波器强度的参数。值越大，去噪效果越明显。
        # hColor: 与 h 类似，但用于彩色图像。通常设为与 h 相同。
        # templateWindowSize: 用于计算权重的模板块大小，必须是奇数。
        # searchWindowSize: 用于搜索相似窗口的区域大小，必须是奇数。
        if len(image.shape) > 2 and image.shape[2] == 3:  # 如果是彩色图
            denoised = cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)
        else:  # 如果是灰度图
            denoised = cv2.fastNlMeansDenoising(image, None, strength, 7, 21)
        return denoised

    elif method == 'gaussian':
        # 高斯模糊
        # ksize: 高斯核的大小，必须是正奇数元组 (width, height)。
        if not (isinstance(strength, int) and strength > 0 and strength % 2 == 1):
            raise ValueError("对于高斯模糊, strength 必须是正奇数 (e.g., 3, 5, 7)。")
        return cv2.GaussianBlur(image, (strength, strength), 0)

    elif method == 'median':
        # 中值滤波
        # ksize: 核的大小，必须是大于1的正奇数。
        if not (isinstance(strength, int) and strength > 1 and strength % 2 == 1):
            raise ValueError("对于中值滤波, strength 必须是大于1的正奇数 (e.g., 3, 5, 7)。")
        return cv2.medianBlur(image, strength)

    else:
        raise ValueError(f"未知的方法: {method}. 可选值为 'nlm', 'gaussian', 'median'.")


# --- 如何使用这个函数的示例 ---
if __name__ == "__main__":
    # 1. 读取一张图片
    # 请将 "your_image.jpg" 替换成你自己的图片路径
    # 如果图片路径包含中文，请使用下面的方式读取
    # image_path = "测试图片.jpg"
    # original_image = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), -1)
    INPUT_FOLDER = r"E:\projects\python\data\event\gpu_noised_reconstructed_frames_100ms"
    image_files = sorted([f for f in os.listdir(INPUT_FOLDER) if f.endswith('.png')])
    nlm_dir = "gpu_denoised_reconstructed_frames_100ms_nlm"
    gaussian_dir = "gpu_denoised_reconstructed_frames_100ms_gaussian"
    median_dir = "gpu_denoised_reconstructed_frames_100ms_median"
    os.makedirs(nlm_dir, exist_ok=True)
    os.makedirs(gaussian_dir, exist_ok=True)
    os.makedirs(median_dir, exist_ok=True)
    if not image_files:
        print("文件夹 中没有找到 .png 格式的图片。")
        exit(1)
    for filename in tqdm(image_files, desc="正在处理图片"):
        try:
            file_name = os.path.join(INPUT_FOLDER, filename)
            original_image = cv2.imread(file_name)
            if original_image is None:
                raise FileNotFoundError(f"错误：无法读取图片，请检查路径是否正确: {file_name}")
            output_path = filename

            # 示例1：使用非局部均值去噪 (默认)
            denoised_nlm = denoise_image(original_image, method='nlm', strength=10)
            output_path_nlm = os.path.join(nlm_dir, output_path)
            cv2.imwrite(output_path_nlm, denoised_nlm)

            # 示例2：使用高斯模糊
            denoised_gaussian = denoise_image(original_image, method='gaussian', strength=5)
            output_path_gaussian = os.path.join(gaussian_dir, output_path)
            cv2.imwrite(output_path_gaussian , denoised_gaussian)

            # 示例3：使用中值滤波
            denoised_median = denoise_image(original_image, method='median', strength=5)
            output_path_median = os.path.join(median_dir, output_path)
            cv2.imwrite(output_path_median, denoised_median)
        except FileNotFoundError as e:
            print(e)
        except Exception as e:
            print(f"发生了一个错误: {e}")