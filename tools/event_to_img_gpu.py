import os
import cv2
import numpy as np
import cupy as cp
import time


def reconstruct_events_to_images(events, output_folder, output_name, sensor_size=(1280, 720)):
    # 确保输出文件夹存在
    os.makedirs(output_folder, exist_ok=True)

    # 1. 直接在 GPU 上创建初始图像
    image_gpu = cp.full((sensor_size[1], sensor_size[0], 3), 128, dtype=cp.uint8)

    # 2. (核心修正) 先在 CPU 上从结构化数组中提取 x, y 坐标
    x_coords_cpu = events['x']
    y_coords_cpu = events['y']

    # 3. 将提取出的简单坐标数组发送到 GPU
    # 使用 cp.intp 是一种更安全的做法，可以确保数据类型与索引兼容
    x_coords_gpu = cp.asarray(x_coords_cpu, dtype=cp.intp)
    y_coords_gpu = cp.asarray(y_coords_cpu, dtype=cp.intp)

    # 4. 在 GPU 上使用高级索引批量设置像素值
    image_gpu[y_coords_gpu, x_coords_gpu] = cp.array([0, 0, 0], dtype=cp.uint8)

    # 5. 将处理完的图像从 GPU 传回 CPU
    image_cpu = cp.asnumpy(image_gpu)

    # 6. 保存图像
    frame_filename = os.path.join(output_folder, output_name)

    # (逻辑修正) 打印正确的文件路径变量
    # print(f"Saving frame: {frame_filename}")

    # (逻辑修正) 保存从GPU传回的、处理过的图像 image_cpu
    cv2.imwrite(frame_filename, image_cpu)


if __name__ == "__main__":
    dir_path = r"E:\projects\final_Camera-Calibration-Reconstruct\npy_path"
    output_dir = r"E:\projects\python\tools\test_50ms"
    idx = 0

    begin = time.perf_counter()

    while True:
        file_name = f"event_frame_{idx}.npy"
        path = os.path.join(dir_path, file_name)

        if os.path.exists(path):
            try:
                # 加载结构化数组
                events = np.load(path)
                # 确保数组不为空
                if events.size > 0:
                    output_filename = f"event_frame_{idx}.png"
                    reconstruct_events_to_images(events, output_dir, output_filename)
                else:
                    print(f"Skipping empty event file: {file_name}")
                idx += 1
            except Exception as e:
                print(f"Error processing file {file_name}: {e}")
                break  # 如果某个文件处理出错，可以选择中断循环
        else:
            # 当找不到下一个文件时，说明处理完成
            print("No more files found. Finishing.")
            break

    end = time.perf_counter()

    if idx > 0:
        print(f"Processed {idx} files.")
        print(f"Average time per file: {(end - begin) / idx:.4f} seconds")
    else:
        print("No files were processed.")