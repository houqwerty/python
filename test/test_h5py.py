import h5py
import numpy as np

# 示例文件名
file_path = r'E:\projects\python\data\event\output.hdf5'
def print_hdf5_structure(group, indent=''):
    """递归函数，用于打印HDF5文件结构"""
    for key in group.keys():
        item = group[key]
        if isinstance(item, h5py.Group):
            print(f"{indent}Group: {key}")
            print_hdf5_structure(item, indent + '  ')
        elif isinstance(item, h5py.Dataset):
            print(f"{indent}Dataset: {key} (Shape: {item.shape}, Dtype: {item.dtype})")
        # 打印属性
        for attr_key, attr_val in item.attrs.items():
            print(f"{indent}  - Attr: {attr_key} = {attr_val}")
# 以只读模式('r')打开文件
with h5py.File(file_path, 'r') as f:
    print(f"文件 '{file_path}' 已以只读模式打开。")
    print_hdf5_structure(f)
    data = f['/CD/events']
    print(data.size)
    # x_values = data['x']
    # y_values = data['y']
    # p_values = data['p']
    # t_values = data['t']
    # max_x = max(data['x'])
    # min_x = min(data['x'])
    # max_y = max(data['y'])
    # min_y = min(data['y'])
    # max_p = max(data['p'])
    # min_p = min(data['p'])
    # max_t = max(data['t'])
    # min_t = min(data['t'])
    # print(f"x:max:{max_x}, min:{min_x}")
    # print(f"y:max:{max_y}, min:{min_y}")
    # print(f"p:max:{max_p}, min:{min_p}")
    # print(f"t:max:{max_t}, min:{min_t}")
    # print(f"x_values:{x_values}, x_values:{x_values.size}")
    # print(f"y_values:{y_values}, y_values:{y_values.size}")
    # print(f"p_values:{p_values}, p_values:{p_values.size}")
    # print(f"t_values:{t_values}, t_values:{t_values.size}")
     # print(f['/CD/events'])