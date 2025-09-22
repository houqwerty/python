import os
import numpy as np
import cv2
from tqdm import tqdm

# --- 1. 参数 ---
SENSOR_WIDTH = 128
SENSOR_HEIGHT = 128
CLOCKTICK_TO_SECONDS = 128 * 1e-9


def load_and_parse_events(file_path):
    """从 data.log.txt 加载并解析事件数据。"""
    dataset = []
    # ... (此函数代码与之前完全相同) ...
    with open(file_path, "r") as f:
        for line in f:
            parts = line.strip().split(' ')
            if len(parts) == 6:
                try:
                    clocktick = int(parts[1])
                    polarity = int(parts[2])
                    x = int(parts[3])
                    y = int(parts[4])
                    timestamp_sec = clocktick * CLOCKTICK_TO_SECONDS
                    dataset.append((timestamp_sec, x, y, polarity))
                except (ValueError, IndexError):
                    continue
    return dataset


def load_ground_truth(file_path):
    """
    从 data.log.GT 加载小球位置的真值数据。
    文件格式: [TIME YPOSITION XPOSITION RADIUS]
    """
    print(f"正在从 {file_path} 加载真值数据...")
    try:
        # 直接使用 numpy 加载，非常高效
        # 返回格式: N x 4 的数组，列分别为 t, y, x, r
        gt_data = np.loadtxt(file_path)
        return gt_data
    except IOError:
        print(f"错误: 无法找到或读取真值文件: {file_path}")
        return None


def reconstruct_events_to_images(events_list, output_folder, time_interval=0.01):
    """将事件列表转换为一系列图像帧。"""
    # ... (此函数代码与之前基本相同) ...
    if not events_list:
        print("错误: 事件列表为空。")
        return 0, None, None  # 返回0表示没有生成帧

    os.makedirs(output_folder, exist_ok=True)
    dtype = [('t', np.float64), ('x', np.int16), ('y', np.int16), ('p', np.int8)]
    events = np.array(events_list, dtype=dtype)
    events = np.sort(events, order='t')

    min_ts = events['t'].min()
    max_ts = events['t'].max()

    print("正在将事件流还原为图片...")
    frame_count = 0
    current_ts = min_ts

    total_steps = int((max_ts - min_ts) / time_interval)
    with tqdm(total=total_steps, desc="正在还原帧") as pbar:
        while current_ts < max_ts:
            mask = (events['t'] >= current_ts) & (events['t'] < (current_ts + time_interval))
            window_events = events[mask]

            if len(window_events) > 0:
                image = np.full((SENSOR_HEIGHT, SENSOR_WIDTH, 3), 128, dtype=np.uint8)
                on_events = window_events[window_events['p'] == 1]
                off_events = window_events[window_events['p'] == 0]
                image[on_events['y'], on_events['x']] = (255, 255, 255)
                image[off_events['y'], off_events['x']] = (0, 0, 0)
                filename = os.path.join(output_folder, f"frame_{frame_count:05d}.png")
                cv2.imwrite(filename, image)
                frame_count += 1

            current_ts += time_interval
            pbar.update(1)

    print(f"\n图片还原完成！共生成 {frame_count} 帧。")
    return frame_count, min_ts, max_ts


def correlate_frames_with_ground_truth(gt_data, output_folder, frame_count, start_ts, time_interval):
    """
    将生成的每一帧与最接近的真值数据进行关联，并输出标注文件。
    """
    if gt_data is None or gt_data.size == 0:
        print("错误: 真值数据为空，无法进行关联。")
        return

    print("正在关联帧与真值数据...")
    output_annotation_file = os.path.join(output_folder, "annotations.txt")

    # 提取真值数据的时间戳列，用于快速搜索
    gt_timestamps = gt_data[:, 0]

    with open(output_annotation_file, "w") as f:
        # 写入文件头
        f.write("# frame_filename,gt_timestamp,x_position,y_position,radius\n")

        for i in tqdm(range(frame_count), desc="正在生成标注"):
            frame_filename = f"frame_{i:05d}.png"

            # 计算当前帧的中心时间点
            frame_mid_ts = start_ts + (i + 0.5) * time_interval

            # 找到时间上最接近的真值数据点的索引
            closest_gt_index = np.argmin(np.abs(gt_timestamps - frame_mid_ts))

            # 获取对应的真值数据行 [TIME YPOSITION XPOSITION RADIUS]
            gt_entry = gt_data[closest_gt_index]
            gt_t, gt_y, gt_x, gt_r = gt_entry

            # 写入文件，注意我们将坐标顺序调整为更常规的 (x, y)
            f.write(f"{frame_filename},{gt_t},{gt_x},{gt_y},{gt_r}\n")

    print(f"标注文件 'annotations.txt' 已成功生成在 '{output_folder}' 文件夹中。")


# --- 主程序入口 ---
if __name__ == "__main__":
    # TODO: 请修改为您的文件路径
    EVENTS_FILE_PATH = r"E:\projects\python\data\ball\EDPR_DVS_BALLTRACKING\fasthandtrim\dvs\data.log.txt"
    GT_FILE_PATH = r"E:\projects\python\data\ball\EDPR_DVS_BALLTRACKING\fasthandtrim\dvs\data.log.GT"

    OUTPUT_DIR = "ball_tracking_output"
    TIME_WINDOW = 0.01  # 每帧10毫秒

    if not os.path.exists(EVENTS_FILE_PATH) or not os.path.exists(GT_FILE_PATH):
        print("错误: 请确保 EVENTS_FILE_PATH 和 GT_FILE_PATH 变量指向了正确的文件。")
    else:
        # 1. 加载事件数据
        parsed_events = load_and_parse_events(EVENTS_FILE_PATH)

        # 2. 加载真值数据
        ground_truth_data = load_ground_truth(GT_FILE_PATH)

        # 3. 还原图片
        num_frames, min_timestamp, _ = reconstruct_events_to_images(parsed_events, OUTPUT_DIR,
                                                                    time_interval=TIME_WINDOW)

        # 4. 如果成功生成了图片，则进行关联
        if num_frames > 0:
            correlate_frames_with_ground_truth(
                gt_data=ground_truth_data,
                output_folder=OUTPUT_DIR,
                frame_count=num_frames,
                start_ts=min_timestamp,
                time_interval=TIME_WINDOW
            )