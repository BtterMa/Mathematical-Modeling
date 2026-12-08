import numpy as np
import matplotlib.pyplot as plt

# 假设楼梯踏步宽度归一化到 x ∈ [0,1]
x_vals = np.linspace(0, 1, 50)  # 采样 50 个点模拟测量

# 真实参数（仅用于生成模拟数据）
N_true = 50000       # 总人次
delta_d0_true = 0.0001  # 材料相关系数
mu_true = 0.5        # 高斯分布均值
sigma_true = 0.15    # 高斯分布标准差

# 定义一个高斯分布函数来表示踩踏概率 P(x)
def P_gaussian(x, mu, sigma):
    return np.exp(-(x - mu)**2 / (2 * sigma**2))

# 计算理想磨损曲线 (无噪声)
P_vals = P_gaussian(x_vals, mu_true, sigma_true)
d_ideal = delta_d0_true * N_true * P_vals

# 叠加噪声，模拟实际观测误差
noise_std = 0.05 * np.max(d_ideal)  # 噪声量为最大磨损深度的 5%
np.random.seed(42)                  # 固定随机种子便于复现
d_observed = d_ideal + np.random.normal(0, noise_std, size=len(x_vals))

# 可视化结果
plt.figure(figsize=(10, 6))
plt.plot(x_vals, d_ideal, label='Ideal Wear Curve', color='blue', linestyle='--')
plt.scatter(x_vals, d_observed, label='Observed Wear Data', color='red', alpha=0.7)
plt.xlabel('Normalized Stair Tread Width (x)')
plt.ylabel('Wear Depth')
plt.title('Staircase Wear Simulation')
plt.legend()
plt.grid(True)
plt.show()

def wear_model(x, N, delta_d0, mu, sigma):
    """
    楼梯磨损模型：
    d_model(x) = N * delta_d0 * exp(-(x - mu)^2 / (2*sigma^2))
    """
    return N * delta_d0 * np.exp(-(x - mu)**2/(2*sigma**2))