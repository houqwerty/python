import os
import cv2
import numpy as np

def reconstruct_events_to_images(events, output_folder,output_name, sensor_size=(1280, 720), time_interval=100):
    os.makedirs(output_folder, exist_ok=True)
    image = np.full((sensor_size[1], sensor_size[0], 3), 128, dtype=np.uint8)

    for [x,y,p,t] in events:
        image[y, x] = (0, 0, 0)  # 黑色
    # import cupy as cp
    #
    # # 假设 sensor_size 是一个二元组 (width, height)
    # # 在 GPU 上创建初始图像数组
    # image_gpu = cp.full((sensor_size[1], sensor_size[0], 3), 128, dtype=cp.uint8)
    #
    # # 假设 events 是一个 NumPy 数组或列表，包含 [x, y, p, t]
    # # 将其转换为 CuPy 数组（如果还不是的话）
    # events_gpu = cp.asarray(events)
    #
    # # 分离坐标。CuPy 支持类似的切片操作
    # x_coords_cpu = events['x']
    # y_coords_cpu = events['y']
    #
    # # 关键步骤：使用 CuPy 的高级索引在 GPU 上批量赋值
    # # 这行代码会并行地在所有指定坐标位置写入黑色
    # image_gpu[y_coords, x_coords] = (0, 0, 0)
    #
    # # 如果你需要将结果传回 CPU 进行处理或保存，可以使用：
    # image_cpu = cp.asnumpy(image_gpu)
    frame_filename = os.path.join(output_folder, output_name)
    # print(filename)
    cv2.imwrite(frame_filename, image)
if __name__ == "__main__":
    dir_path = r"E:\projects\final_Camera-Calibration-Reconstruct\npy_path_30000"
    output_dir = r"E:\projects\python\data\test_50ms_30000"
    idx = 0
    import time
    begin = time.perf_counter()
    while True:
        file_name = f"event_frame_{idx}.npy"
        path = os.path.join(dir_path, file_name)
        if os.path.exists(path):
            events = np.load(path)
            filename = f"event_frame_{idx}.png"
            reconstruct_events_to_images(events, output_dir, filename)
            idx += 1
        else:
            break
    end = time.perf_counter()
    print(f"ave_time:{(end - begin) / idx}")