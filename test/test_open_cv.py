import cv2

try:
    # 打印 CUDA 设备数量
    count = cv2.cuda.getCudaEnabledDeviceCount()
    print(f"检测到 CUDA 设备数量: {count}")

    if count > 0:
        print("太棒了！你的 OpenCV 已启用 CUDA。")
        cv2.cuda.printCudaDeviceInfo(0)
    else:
        print("问题所在：你的 OpenCV 版本没有 CUDA 支持。")

    print("\n--- OpenCV 构建信息 ---")
    # 打印详细的构建信息，我们需要查看 CUDA 部分
    build_info = cv2.getBuildInformation()

    # 找到关于 CUDA 的部分并打印
    cuda_section_start = build_info.find("NVIDIA CUDA")
    if cuda_section_start != -1:
        cuda_section_end = build_info.find("\n\n", cuda_section_start)
        print(build_info[cuda_section_start:cuda_section_end])
    else:
        print("在构建信息中未找到 NVIDIA CUDA 部分。")

except Exception as e:
    print(f"发生错误: {e}")
    print("这通常意味着你的 OpenCV 版本根本没有编译 CUDA 模块。")