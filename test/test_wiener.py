import cv2
import numpy as np
import matplotlib.pyplot as plt
original_image = cv2.imread(r'E:\projects\python\test\frame_00201.png', cv2.IMREAD_GRAYSCALE)

# 添加高斯噪声
mean = 0
sigma = 25  # 噪声标准差
gaussian_noise = np.random.normal(mean, sigma, original_image.shape)
noisy_image = original_image
def estimate_power_spectrum(image):
    """估计图像的功率谱密度 (PSD)"""
    f = np.fft.fft2(image)  # 二维傅里叶变换
    fshift = np.fft.fftshift(f)  # 将零频率分量移到中心
    power_spectrum = np.abs(fshift) ** 2  # 计算功率谱
    return power_spectrum

# 估计原始图像和噪声的功率谱 (注：实际中原始图像可能未知)
S_g = estimate_power_spectrum(original_image)
S_n = estimate_power_spectrum(gaussian_noise)

# 计算维纳滤波器传递函数 H(u, v)
H = S_g / (S_g + S_n)
# 对含噪图像进行傅里叶变换并中心化
F_noisy = np.fft.fft2(noisy_image)
F_noisy_shift = np.fft.fftshift(F_noisy)

# 在频域应用维纳滤波器
F_filtered = F_noisy_shift * H

# 将滤波后的结果反变换回空域
filtered_image = np.abs(np.fft.ifft2(np.fft.ifftshift(F_filtered)))

# 确保图像像素值在有效范围内
filtered_image = np.clip(filtered_image, 0, 255).astype(np.uint8)
plt.figure(figsize=(12, 6))

plt.subplot(1, 3, 1)
plt.imshow(original_image, cmap='gray')
plt.title('Original Image')
plt.axis('off')

plt.subplot(1, 3, 2)
plt.imshow(noisy_image, cmap='gray')
plt.title('Noisy Image')
plt.axis('off')

plt.subplot(1, 3, 3)
plt.imshow(filtered_image, cmap='gray')
plt.title('Wiener Filtered Image')
plt.axis('off')

plt.tight_layout()
plt.show()