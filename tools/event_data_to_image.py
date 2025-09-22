import os

import h5py
import numpy as np
import cv2
from tqdm import tqdm


def reconstruct_events_to_images(events, output_folder,output_name, sensor_size=(128, 128), time_interval=100):
    """
    将事件数据流（已去噪）转换为一系列图像帧并保存。
    """
    if events.size == 0:
        print("错误：输入的事件数组为空，无法生成图像。")
        return

    os.makedirs(output_folder, exist_ok=True)

    min_ts = events['t'].min()
    max_ts = events['t'].max()

    print(f"开始还原图像... 时间窗口: {time_interval * 1000:.1f} ms")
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
    idx = 0
    dir_path = r"E:\projects\final_Camera-Calibration-Reconstruct\npy_path"
    file_path = r"E:\projects\python\data\event\output.hdf5"
    OUTPUT_FOLDER = "test_50ms_zcs"
    SENSOR_RESOLUTION = (1280, 720)
    RECONSTRUCTION_TIME_WINDOW = 25000  # 10ms

    # 去噪滤波器参数 (您可以调整这些值)
    # 检查 1 毫秒 (1e-3 秒) 内的邻居事件
    DENOISE_TIME_WINDOW = 2500
    # 检查 3x3 (半径为1) 的邻域
    DENOISE_SPATIAL_RADIUS = 1
    while True:
        file_path = f"event_frame_{idx}.npy"
        file_path = os.path.join(dir_path, file_path)
        print(file_path)
        if os.path.exists(file_path):
            events = np.load(file_path)
            reconstruct_events_to_images(
                events=events,
                output_folder=OUTPUT_FOLDER,
                output_name=f"img_{idx}.png",
                sensor_size=SENSOR_RESOLUTION,
                time_interval=RECONSTRUCTION_TIME_WINDOW
            )
            idx += 1
        else:
            continue
    # --- 参数配置 ---


        # # 3. 去噪声
        # denoised_events_np = denoise_events(
        #     raw_events_np,
        #     sensor_size=SENSOR_RESOLUTION,
        #     time_window=DENOISE_TIME_WINDOW,
        #     spatial_radius=DENOISE_SPATIAL_RADIUS
        # )

        # 4. 还原（使用去噪后的数据）
