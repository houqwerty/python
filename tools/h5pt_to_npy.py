import os
# import hdf5plugin
# import tables
# os.environ["HDF5_PLUGIN_PATH"] = hdf5plugin.PLUGINS_PATH
# print(f"HDF5插件路径设置为: {os.environ['HDF5_PLUGIN_PATH']}")
# print(f"插件版本: {hdf5plugin.version}")
import h5py
import numpy as np
# print(hdf5plugin.version)
# 定义 HDF5 文件路径和目标 .npy 文件路径
h5_path = r'D:\download\calibration.hdf5'
npy_path = "calibration.npy"
dataset_path_in_h5 = '/CD/events'
print(f"正在打开 HDF5 文件: {h5_path}")
print("文件是否为有效HDF5:", h5py.is_hdf5(h5_path))

with h5py.File(h5_path, 'r') as f:
    print(f[dataset_path_in_h5].dtype)
    dataset = f[dataset_path_in_h5]
    dtype = [('x', np.int16), ('y', np.int16), ('p', np.int8), ('t', np.int64)]
    structured_array = np.array(dataset, dtype=dtype)
    print(max(structured_array['t']), min(structured_array['t']))
    print(max(structured_array['x']), min(structured_array['x']))
    print(max(structured_array['y']), min(structured_array['y']))
    print(max(structured_array['p']), min(structured_array['p']))
# 使用 NumPy 将数据保存为 .npy 文件
    np.save(npy_path, structured_array)
    print(f"数据已成功转换为 .npy 格式并保存到: {npy_path}")