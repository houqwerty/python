import os

import h5py
import numpy as np
import cv2
from tqdm import tqdm


def load_event_data(file_path):
    """
    从文本文件中加载事件数据。
    """
    print(f"正在从 {file_path} 加载事件数据...")
    typed_dataset = []
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split(' ')
            if len(parts) == 6:
                try:
                    event_tuple = (
                        float(parts[1]),  # timestamp (t)
                        int(parts[3]),  # x
                        int(parts[4]),  # y
                        int(parts[2])  # polarity (p)
                    )
                    typed_dataset.append(event_tuple)
                except ValueError:
                    print(f"警告：跳过格式错误的行: {line.strip()}")
                    continue
    return typed_dataset


def denoise_events(events, sensor_size=(128, 128), time_window=1e-3, spatial_radius=1):
    """
    使用时空关联滤波器对事件数据进行去噪。

    Args:
        events (np.ndarray): NumPy 结构化数组，包含 ('t', 'x', 'y', 'p')。
        sensor_size (tuple): 传感器分辨率 (宽, 高)。
        time_window (float): (秒) 用于检查邻居事件的时间窗口。
        spatial_radius (int): 空间邻域的半径（例如，1 表示 3x3 邻域）。

    Returns:
        np.ndarray: 去噪后的事件数组。
    """
    if events.size == 0:
        return events

    print(f"开始去噪... 原始事件数: {len(events)}")

    # 创建一个记录每个像素最近事件时间的“时间表面”
    timestamp_map = np.zeros((sensor_size[1], sensor_size[0]), dtype=np.float64)

    # 用于标记每个事件是否为噪声的布尔数组
    is_not_noise = np.zeros(len(events), dtype=bool)

    # 确保事件按时间排序
    events = np.sort(events, order='t')

    for i in tqdm(range(len(events)), desc="正在去噪"):
        ev = events[i]
        x, y, t = ev['x'], ev['y'], ev['t']

        # 定义空间邻域范围，并确保不越界
        x_min = max(0, x - spatial_radius)
        x_max = min(sensor_size[0] - 1, x + spatial_radius)
        y_min = max(0, y - spatial_radius)
        y_max = min(sensor_size[1] - 1, y + spatial_radius)

        # 提取邻域内的时间戳
        neighborhood = timestamp_map[y_min:y_max + 1, x_min:x_max + 1]

        # 检查邻域内是否有任何一个事件的时间戳足够接近
        if np.any((t - neighborhood) < time_window):
            is_not_noise[i] = True

        # 更新当前像素的时间戳
        timestamp_map[y, x] = t

    filtered_events = events[is_not_noise]
    print(f"去噪完成！剩余事件数: {len(filtered_events)} ({len(filtered_events) / len(events) * 100:.2f}%)")
    return filtered_events


def reconstruct_events_to_images(events, output_folder, sensor_size=(128, 128), time_interval=0.01):
    """
    将事件数据流（已去噪）转换为一系列图像帧并保存。
    """
    if events.size == 0:
        print("错误：输入的事件数组为空，无法生成图像。")
        return

    os.makedirs(output_folder, exist_ok=True)

    min_ts = events['t'].min()
    max_ts = events['t'].max()

    print(f"开始还原图像... 时间窗口: {time_interval / 1000:.1f} ms")
    frame_count = 0
    current_frame_start_ts = min_ts

    total_steps = int((max_ts - min_ts) / time_interval)
    with tqdm(total=total_steps, desc="正在还原帧") as pbar:
        while current_frame_start_ts < max_ts:
            current_frame_end_ts = current_frame_start_ts + time_interval

            events_in_window_mask = (events['t'] >= current_frame_start_ts) & (events['t'] < current_frame_end_ts)
            events_in_window = events[events_in_window_mask]

            if len(events_in_window) > 0:
                image = np.full((sensor_size[1], sensor_size[0], 3), 128, dtype=np.uint8)

                on_events = events_in_window[events_in_window['p'] == 1]
                off_events = events_in_window[events_in_window['p'] == 0]

                image[on_events['y'], on_events['x']] = (255, 255, 255)  # 白色
                image[off_events['y'], off_events['x']] = (0, 0, 0)  # 黑色

                frame_filename = os.path.join(output_folder, f"frame_{frame_count:05d}.png")
                cv2.imwrite(frame_filename, image)
                frame_count += 1

            current_frame_start_ts += time_interval
            pbar.update(1)

    print(f"\n处理完成！共生成 {frame_count} 张图片，保存在 '{output_folder}' 文件夹中。")


# --- 主程序入口 ---
if __name__ == "__main__":
    # --- 参数配置 ---
    file_path = r"E:\projects\python\data\event\output.hdf5"
    OUTPUT_FOLDER = "denoised_reconstructed_frames_10ms"
    SENSOR_RESOLUTION = (1280, 720)
    RECONSTRUCTION_TIME_WINDOW = 10000  # 10ms

    # 去噪滤波器参数 (您可以调整这些值)
    # 检查 1 毫秒 (1e-3 秒) 内的邻居事件
    DENOISE_TIME_WINDOW = 1000
    # 检查 3x3 (半径为1) 的邻域
    DENOISE_SPATIAL_RADIUS = 1

    # --- 执行流程 ---

    # 1. 加载数据
    with h5py.File(file_path, 'r') as f:
        print(f"文件 '{file_path}' 已以只读模式打开。")
        data = f['/CD/events']
        # x_values = data['x']
        # y_values = data['y']
        # p_values = data['p']
        # t_values = data['t']
        dtype = [('t', np.float64), ('x', np.int16), ('y', np.int16), ('p', np.int8)]
        raw_events_np = np.array(data, dtype=dtype)

        # # 3. 去噪声
        # denoised_events_np = denoise_events(
        #     raw_events_np,
        #     sensor_size=SENSOR_RESOLUTION,
        #     time_window=DENOISE_TIME_WINDOW,
        #     spatial_radius=DENOISE_SPATIAL_RADIUS
        # )

        # 4. 还原（使用去噪后的数据）
        reconstruct_events_to_images(
            events=raw_events_np,
            output_folder=OUTPUT_FOLDER,
            sensor_size=SENSOR_RESOLUTION,
            time_interval=RECONSTRUCTION_TIME_WINDOW
        )