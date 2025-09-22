import cv2
import numpy as np
import glob
import os
from typing import List, Dict, Tuple, Any


class GPUImageProcessor:
    """
    一个使用 GPU (OpenCV CUDA) 进行批量图像处理的类。
    功能包括：去噪、调整大小、翻转。
    """

    def __init__(self, gpu_id: int = 0):
        """
        初始化处理器并检查 CUDA 设备。

        Args:
            gpu_id (int): 要使用的 GPU 设备 ID。
        """
        # 检查 CUDA 是否可用
        if cv2.cuda.getCudaEnabledDeviceCount() == 0:
            raise RuntimeError("未检测到支持 CUDA 的 GPU 设备。请确保已安装正确的驱动和 CUDA 版本的 OpenCV。")

        cv2.cuda.setDevice(gpu_id)
        self.gpu_id = gpu_id
        print(f"GPU 图像处理器已在设备 {gpu_id} 上成功初始化。")
        print(f"设备名称: {cv2.cuda.DeviceInfo(gpu_id).name()}")

    def _upload_images(self, images_cpu: List[np.ndarray]) -> List[cv2.cuda_GpuMat]:
        """将 CPU 上的 NumPy 图像列表上传到 GPU 成为 GpuMat 列表。"""
        images_gpu = []
        for img in images_cpu:
            gpu_mat = cv2.cuda_GpuMat()
            gpu_mat.upload(img)
            images_gpu.append(gpu_mat)
        return images_gpu

    def _download_images(self, images_gpu: List[cv2.cuda_GpuMat]) -> List[np.ndarray]:
        """将 GPU 上的 GpuMat 列表下载回 CPU 成为 NumPy 图像列表。"""
        return [gpu_mat.download() for gpu_mat in images_gpu]

    def denoise(self, images: List[np.ndarray], method: str = 'nlm', strength: int = 10) -> List[np.ndarray]:
        """
        对一批图像进行去噪。

        Args:
            images (List[np.ndarray]): 输入的 CPU 图像列表。
            method (str): 'nlm' (非局部均值), 'gaussian', 'median'。
            strength (int): 去噪强度。对于高斯和中值，这代表核大小（必须是奇数）。

        Returns:
            List[np.ndarray]: 去噪后的 CPU 图像列表。
        """
        if not images:
            return []

        images_gpu = self._upload_images(images)
        denoised_gpu = []

        for gpu_mat in images_gpu:
            if method == 'nlm':
                # 注意：CUDA 的 NLM 实现与 CPU 版本略有不同，它是一个创建器
                nlm_filter = cv2.cuda.createNonLocalMeansFilter()
                denoised_mat = nlm_filter.apply(gpu_mat)
            elif method == 'gaussian':
                if not (strength > 0 and strength % 2 == 1):
                    raise ValueError("高斯模糊强度必须是正奇数。")
                gauss_filter = cv2.cuda.createGaussianFilter(gpu_mat.type(), -1, ksize=(strength, strength), sigma1=0)
                denoised_mat = gauss_filter.apply(gpu_mat)
            elif method == 'median':
                # CUDA 中值滤波需要特定的创建器，且对图像类型和大小有要求
                # 这里我们使用一个更通用的方式，但请注意其限制
                # median_filter = cv2.cuda.createMedianFilter(gpu_mat.type(), strength)
                # denoised_mat = median_filter.apply(gpu_mat)
                # 为了通用性，如果中值滤波在GPU上遇到问题，可以回退到CPU
                print("警告：GPU 中值滤波限制较多，此示例将回退到CPU版本。")
                temp_cpu = gpu_mat.download()
                denoised_cpu = cv2.medianBlur(temp_cpu, strength)
                denoised_mat = cv2.cuda_GpuMat()
                denoised_mat.upload(denoised_cpu)
            else:
                raise ValueError(f"未知方法: {method}")
            denoised_gpu.append(denoised_mat)

        return self._download_images(denoised_gpu)

    def resize(self, images: List[np.ndarray], size: Tuple[int, int], interpolation=cv2.INTER_LINEAR) -> List[
        np.ndarray]:
        """
        调整一批图像的大小。

        Args:
            images (List[np.ndarray]): 输入的 CPU 图像列表。
            size (Tuple[int, int]): 目标尺寸 (宽度, 高度)。
            interpolation: 插值方法。

        Returns:
            List[np.ndarray]: 调整大小后的 CPU 图像列表。
        """
        if not images:
            return []

        images_gpu = self._upload_images(images)
        resized_gpu = [cv2.cuda.resize(gpu_mat, size, interpolation=interpolation) for gpu_mat in images_gpu]
        return self._download_images(resized_gpu)

    def flip(self, images: List[np.ndarray], flip_code: int) -> List[np.ndarray]:
        """
        翻转一批图像。

        Args:
            images (List[np.ndarray]): 输入的 CPU 图像列表。
            flip_code (int): 翻转代码 (0: 垂直, 1: 水平, -1: 两者)。

        Returns:
            List[np.ndarray]: 翻转后的 CPU 图像列表。
        """
        if not images:
            return []

        images_gpu = self._upload_images(images)
        flipped_gpu = [cv2.cuda.flip(gpu_mat, flip_code) for gpu_mat in images_gpu]
        return self._download_images(flipped_gpu)

    def process(self, images: List[np.ndarray], operations: List[Dict[str, Any]]) -> List[np.ndarray]:
        """
        通过一个操作流水线处理一批图像，以获得最高效率。
        数据只在流水线开始时上传到GPU，结束时下载回CPU。

        Args:
            images (List[np.ndarray]): 输入的 CPU 图像列表。
            operations (List[Dict]): 操作指令列表。例如:
                [
                    {'type': 'resize', 'params': {'size': (500, 500)}},
                    {'type': 'denoise', 'params': {'method': 'nlm', 'strength': 10}},
                    {'type': 'flip', 'params': {'flip_code': 1}}
                ]
        Returns:
            List[np.ndarray]: 所有操作完成后的 CPU 图像列表。
        """
        if not images:
            return []

        # 1. 仅上传一次
        gpu_mats = self._upload_images(images)

        # 2. 在 GPU 上执行所有操作
        for op in operations:
            op_type = op.get('type')
            params = op.get('params', {})

            processed_mats = []
            for gpu_mat in gpu_mats:
                if op_type == 'resize':
                    processed_mats.append(cv2.cuda.resize(gpu_mat, **params))
                elif op_type == 'flip':
                    processed_mats.append(cv2.cuda.flip(gpu_mat, **params))
                elif op_type == 'denoise':
                    # GPU 去噪逻辑可以复用但需要单独处理
                    method = params.get('method', 'nlm')
                    strength = params.get('strength', 10)
                    if method == 'nlm':
                        nlm_filter = cv2.cuda.createNonLocalMeansFilter()
                        processed_mats.append(nlm_filter.apply(gpu_mat))
                    elif method == 'gaussian':
                        if not (strength > 0 and strength % 2 == 1): raise ValueError("高斯强度必须为正奇数")
                        gauss_filter = cv2.cuda.createGaussianFilter(gpu_mat.type(), -1, ksize=(strength, strength),
                                                                     sigma1=0)
                        processed_mats.append(gauss_filter.apply(gpu_mat))
                    # 其他去噪方法可以按需添加
                else:
                    print(f"警告：跳过未知操作类型 '{op_type}'")
                    processed_mats.append(gpu_mat)  # 如果操作未知，则原样传递

            gpu_mats = processed_mats  # 将处理结果作为下一次操作的输入

        # 3. 仅下载一次
        return self._download_images(gpu_mats)


# --- 使用示例 ---
if __name__ == "__main__":
    try:
        # 0. 准备一些示例图片
        # 创建一个名为 "input_images" 的文件夹，并放入几张.jpg图片
        if not os.path.exists("input_images"):
            os.makedirs("input_images")
            # 创建一张示例噪点图片
            dummy_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
            noise = np.random.randint(-30, 30, (480, 640, 3), dtype=np.int16)
            dummy_image = np.clip(dummy_image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
            cv2.imwrite("input_images/sample1.jpg", dummy_image)
            cv2.imwrite("input_images/sample2.jpg", cv2.rotate(dummy_image, cv2.ROTATE_90_CLOCKWISE))

        # 1. 初始化处理器
        processor = GPUImageProcessor(gpu_id=0)

        # 2. 加载所有图片
        image_paths = glob.glob("input_images/*.jpg")
        if not image_paths:
            raise FileNotFoundError("在 'input_images' 文件夹中未找到任何 .jpg 图片。")

        print(f"\n加载了 {len(image_paths)} 张图片。")
        original_images = [cv2.imread(p) for p in image_paths]

        # 3. 使用最高效的流水线方法进行批处理
        print("\n--- 使用高效流水线方法 ---")
        pipeline_operations = [
            {'type': 'denoise', 'params': {'method': 'nlm'}},
            {'type': 'resize', 'params': {'size': (800, 600)}},
            {'type': 'flip', 'params': {'flip_code': 1}}  # 水平翻转
        ]

        processed_images = processor.process(original_images, pipeline_operations)
        print("流水线处理完成！")

        # 4. 保存结果
        output_folder = "output_images_gpu"
        os.makedirs(output_folder, exist_ok=True)
        for i, img in enumerate(processed_images):
            output_path = os.path.join(output_folder, f"processed_{i}.jpg")
            cv2.imwrite(output_path, img)

        print(f"\n所有处理后的图片已保存到 '{output_folder}' 文件夹。")

        # 也可以单独调用每个方法
        print("\n--- 单独调用 resize 方法 ---")
        resized_only = processor.resize(original_images, size=(300, 200))
        cv2.imwrite(os.path.join(output_folder, "resized_only_0.jpg"), resized_only[0])
        print("单独调整大小的图片已保存。")

    except RuntimeError as e:
        print(f"\n错误: {e}")
    except FileNotFoundError as e:
        print(f"\n文件错误: {e}")
    except Exception as e:
        print(f"\n发生未知错误: {e}")