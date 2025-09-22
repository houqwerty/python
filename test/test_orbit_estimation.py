import numpy as np

# --- 物理常数 ---
# (从表1.1中获取)
BALL_MASS = 0.0027  # kg
BALL_DIAMETER = 0.040  # m
BALL_RADIUS = BALL_DIAMETER / 2
GRAVITY = 9.81  # m/s^2
AIR_DENSITY = 1.225  # kg/m^3
CROSS_SECTIONAL_AREA = np.pi * BALL_RADIUS ** 2
BALL_VOLUME = (4 / 3) * np.pi * BALL_RADIUS ** 3
BUOYANCY_FORCE = AIR_DENSITY * BALL_VOLUME * GRAVITY

# 经验系数 (可调参数)
C_DRAG = 0.5
C_LIFT = 0.4


def calculate_accelerations(state, omega):
    """
    根据当前状态计算加速度
    state: [px, py, pz, vx, vy, vz]
    omega: [wx, wy, wz] 角速度向量
    """
    pos = state[0:3]
    vel = state[3:6]

    v_mag = np.linalg.norm(vel)
    if v_mag == 0:
        return np.array()

    # 阻力
    drag_force = -0.5 * AIR_DENSITY * CROSS_SECTIONAL_AREA * C_DRAG * v_mag * vel

    # 马格努斯力
    magnus_force = 0.5 * AIR_DENSITY * CROSS_SECTIONAL_AREA * BALL_RADIUS * C_LIFT * np.cross(omega, vel)

    # 总加速度
    total_force = drag_force + magnus_force
    accel = total_force / BALL_MASS

    # 添加重力和浮力
    accel += -GRAVITY + BUOYANCY_FORCE / BALL_MASS

    return accel


def state_transition_function(x, dt, omega):
    """
    非线性状态转移函数 f(x)
    使用欧拉积分法
    """
    accel = calculate_accelerations(x, omega)

    x_next = np.zeros(6)
    x_next[0:3] = x[0:3] + x[3:6] * dt
    x_next[3:6] = x[3:6] + accel * dt

    return x_next


def jacobian_F(x, dt, omega):
    """
    计算状态转移雅可比矩阵 F
    """
    F = np.eye(6)
    F = dt
    F = dt
    F = dt

    vel = x[3:6]
    v_mag = np.linalg.norm(vel)

    if v_mag < 1e-6:  # 避免除以零
        return F

    vx, vy, vz = vel
    wx, wy, wz = omega

    k_d = -0.5 * AIR_DENSITY * CROSS_SECTIONAL_AREA * C_DRAG / BALL_MASS
    k_m = 0.5 * AIR_DENSITY * CROSS_SECTIONAL_AREA * BALL_RADIUS * C_LIFT / BALL_MASS

    # 计算 da/dv 矩阵的偏导数
    dax_dvx = k_d * (v_mag + vx ** 2 / v_mag)
    dax_dvy = k_d * (vx * vy / v_mag) - k_m * wz
    dax_dvz = k_d * (vx * vz / v_mag) + k_m * wy

    day_dvx = k_d * (vy * vx / v_mag) + k_m * wz
    day_dvy = k_d * (v_mag + vy ** 2 / v_mag)
    day_dvz = k_d * (vy * vz / v_mag) - k_m * wx

    daz_dvx = k_d * (vz * vx / v_mag) - k_m * wy
    daz_dvy = k_d * (vz * vy / v_mag) + k_m * wx
    daz_dvz = k_d * (v_mag + vz ** 2 / v_mag)

    dadv = np.array([dax_dvx, dax_dvy, dax_dvz],
                    [day_dvx, day_dvy, day_dvz],
                    [daz_dvx, daz_dvy, daz_dvz])

    F[3:6, 3:6] += dadv * dt

    return F
from filterpy.kalman import ExtendedKalmanFilter
from filterpy.common import Q_discrete_white_noise

# EKF 初始化
ekf = ExtendedKalmanFilter(dim_x=6, dim_z=3)

# 初始状态 [px, py, pz, vx, vy, vz]
# 假设从原点以一定初速度和角度发射
initial_velocity = 15.0  # m/s
launch_angle_xy = np.deg2rad(10)
launch_angle_z = np.deg2rad(20)

vx0 = initial_velocity * np.cos(launch_angle_z) * np.cos(launch_angle_xy)
vy0 = initial_velocity * np.cos(launch_angle_z) * np.sin(launch_angle_xy)
vz0 = initial_velocity * np.sin(launch_angle_z)

ekf.x = np.array([0, 0, 0.1, vx0, vy0, vz0]) # 初始状态估计

# 初始协方差 P: 对初始状态的不确定性
# 对角线上的大数值表示高度不确定
ekf.P = np.eye(6) * 1.0

# 测量噪声 R: 传感器的精度
# 假设位置测量的标准差为 5cm
measurement_noise_std = 0.05
ekf.R = np.diag([measurement_noise_std**2, measurement_noise_std**2, measurement_noise_std**2])

# 过程噪声 Q: 模型的不确定性
# 使用 filterpy 的辅助函数生成
# dt将在循环中设置, q_val表示模型加速度的方差
q_val = 0.01
ekf.Q = Q_discrete_white_noise(dim=3, dt=1.0, var=q_val, block_size=2, order_by_dim=False)

# 测量函数 h(x) 及其雅可比 H
def measurement_function(x):
    return x[0:3]

def jacobian_H(x):
    H = np.zeros((3, 6))
    H = 1
    H = 1
    H = 1
    return H


# --- 模拟参数 ---
dt = 1 / 60.0  # 60Hz的更新频率
total_time = 2.0
timesteps = int(total_time / dt)

# 假设一个恒定的上旋
omega = np.array([0, -120, 0])  # 绕y轴的负向旋转，产生上旋

