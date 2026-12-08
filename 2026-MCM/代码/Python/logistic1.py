import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

# 1. 读取数据
# 确保你的csv文件名为 'global_orbital_launches_2000_2025.csv'
df = pd.read_csv('global_orbital_launches_2000_2025.csv')

# 2. 数据预处理：筛选与题目B相关的发射场
# 题目中提到的10个发射场分别位于：美国(5), 哈萨克斯坦(1), 法属圭亚那(1), 印度(1), 中国(1), 新西兰(1)
# 我们将对应国家/地区的历史发射数据相加
relevant_cols = ['USA', 'China', 'Russia', 'Europe', 'India', 'New Zealand']
# 注意：哈萨克斯坦的拜科努尔通常计入俄罗斯的发射数据中
# 法属圭亚那计入 Europe

df['Relevant_Total'] = df[relevant_cols].sum(axis=1)

# 提取年份(X)和发射数量(Y)
years = df['Year'].values
launches = df['Relevant_Total'].values

# 3. 定义逻辑斯谛增长模型 (Logistic Growth Model)
# L: 饱和值 (理论最大年发射能力)
# k: 增长速率
# t0: 增长拐点年份
def logistic(t, L, k, t0):
    return L / (1 + np.exp(-k * (t - t0)))

# 4. 进行曲线拟合
# 初始猜测 (p0)：
# L=3000 (猜测未来能达到3000次), k=0.1 (增长率), t0=2025 (拐点在2025左右)
# 边界约束 (bounds)：
# L在(0, 10000)之间, k在(0, 1)之间, t0在(2000, 2100)之间
try:
    popt, pcov = curve_fit(logistic, years, launches, 
                           p0=[3000, 0.1, 2025], 
                           bounds=([0, 0, 2000], [10000, 1.0, 2100]),
                           maxfev=5000)
    L_fit, k_fit, t0_fit = popt
    print(f"拟合参数成功: L={L_fit:.2f}, k={k_fit:.4f}, t0={t0_fit:.2f}")
except Exception as e:
    print(f"拟合失败: {e}")
    # 如果自动拟合失败，可以使用物理约束手动设定 L
    L_fit = 4000 
    k_fit = 0.1
    t0_fit = 2050

# 5. 预测未来 (2000年 - 2080年)
future_years = np.arange(2000, 2081)
predicted_launches = logistic(future_years, L_fit, k_fit, t0_fit)

# 6. 绘图结果
plt.figure(figsize=(10, 6))

# 画历史数据点
plt.scatter(years, launches, color='red', label='Historical Data (10 Sites)')

# 画预测曲线
plt.plot(future_years, predicted_launches, color='blue', linewidth=2, label=f'Logistic Prediction (Saturation L={int(L_fit)})')

# 标记关键时间点
plt.axvline(x=2050, color='green', linestyle='--', label='Project Start (2050)')
plt.text(2052, 100, '2050 Start', color='green')

plt.title('Prediction of Annual Rocket Launches for MCM Problem B Sites')
plt.xlabel('Year')
plt.ylabel('Annual Launches')
plt.legend()
plt.grid(True, alpha=0.3)

# 保存图片
plt.savefig('launch_prediction_curve.png')
plt.show()

# 7. 保存预测数据到CSV (可选)
result_df = pd.DataFrame({'Year': future_years, 'Predicted_Launches': np.round(predicted_launches).astype(int)})
result_df.to_csv('predicted_launch_data.csv', index=False)
print("预测数据已保存至 predicted_launch_data.csv")