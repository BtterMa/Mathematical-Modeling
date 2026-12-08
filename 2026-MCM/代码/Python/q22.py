import matplotlib.pyplot as plt
import numpy as np
import random
import json
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import griddata

# 设置中文字体和字体大小
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False
# 设置latex映射
latex_map = {
    "P_r": "Rocket Launch Failure Rate",
    "P_e1": "Cable Swing Rate",
    "P_e2": "Elevator Failure Rate"
}


M_total = 1e8  # 总需求物资（吨）
N_e = 3
C_e = 179000
C0 = N_e * C_e  # 空间电梯年最大运载能力

# 火箭系统
C_r = 500000  # 年最大运载能力（吨）

# 成本参数
c_e0 = 200000  # 空间电梯单位运输成本
c_r0 = 1000000  # 火箭单位运输成本
c_e_min = 50000  # 空间电梯运输成本下限
c_r_min = 200000  # 火箭单位运输成本下限

alpha_e = 0.08  # 电梯技术进步速率
alpha_r = 0.08  # 火箭技术进步速率

# ==================== 失败概率和惩罚参数 ====================
# 失败概率函数参数
# 假设失败概率随技术进步而降低，但存在一个基础失败概率
P_r_base = 0.02  # 火箭基础失败概率
P_e1_base = 0.01  # 空间电梯子系统1基础失败概率
P_e2_base = 0.005  # 空间电梯子系统2基础失败概率

# 失败惩罚常数（单位：每吨运输量的惩罚成本）
c_punish_r = 5000000  # 火箭失败惩罚
c_punish_e1 = 3000000  # 空间电梯子系统1失败惩罚
c_punish_e2 = 2000000  # 空间电梯子系统2失败惩罚

# 失败概率随时间的衰减系数
beta_r = 0.05  # 火箭失败概率衰减系数
beta_e1 = 0.04  # 电梯子系统1失败概率衰减系数
beta_e2 = 0.03  # 电梯子系统2失败概率衰减系数

start_year = 2050

# 时间与编码设置
T_max = 10000
SEGMENT = 10  # 每个决策变量控制 10 年
N_SEG = T_max // SEGMENT  # 决策维度

# 遗传算法参数
population_size = 500  # 候选解
generations = 1000  # 迭代次数
crossover_rate = 0.8  # 交叉概率
elite_size = 50  # 精英保留数量


# ==================== 失败概率函数 ====================
def failure_probability(t, base_prob, beta):
    """
    计算随时间递减的失败概率
    t: 时间（年）
    base_prob: 基础失败概率
    beta: 衰减系数
    """
    # 指数衰减模型：P(t) = base_prob * exp(-beta * t)
    # 设置一个最小失败概率（比如基础值的10%），避免概率降为0
    min_prob = base_prob * 0.15

    # 计算衰减后的概率
    decayed_prob = base_prob * np.exp(-beta * t)

    # 确保概率不低于最小值
    return max(decayed_prob, min_prob)


# ==================== 单位成本模型 ====================
def unit_cost_elevator(t):
    """
    空间电梯单位运输成本（不含失败惩罚）
    """
    return c_e_min + (c_e0 - c_e_min) * (1 + t) ** (-alpha_e)


def unit_cost_rocket(t):
    """
    火箭单位运输成本（包含失败概率影响）
    火箭单位成本(t) = (1+P_r)*[c_min + (c0 - c_min) × (1 + t)^(-α)] + P_r*c_punish_r
    """
    # 火箭失败概率
    P_r = failure_probability(t, P_r_base, beta_r)

    # 基础运输成本
    base_cost = c_r_min + (c_r0 - c_r_min) * (1 + t) ** (-alpha_r)

    # 考虑失败概率后的总成本
    total_cost = (1 + P_r) * base_cost + P_r * c_punish_r

    return total_cost


# ==================== 实际运输量计算 ====================
def actual_transport(x_plan, C_max, failure_probs=None):
    """
    计算考虑失败概率后的实际运输量
    x_plan: 计划运输量
    C_max: 最大运载能力
    failure_probs: 失败概率列表（针对空间电梯）
    """
    if failure_probs is None:
        # 火箭运输
        P_r = failure_probability(0, P_r_base, beta_r)  # 这里t会在主循环中传入
        actual = (1 - P_r) * x_plan
    else:
        # 空间电梯运输
        P_e1, P_e2 = failure_probs
        actual = (1 - P_e1) * (1 - P_e2) * x_plan

    return min(actual, C_max)


# ==================== 自适应变异率 ====================
def get_mutation_rate(gen):
    return 0.15 * (1 - gen / generations) + 0.03


# ==================== 解码函数 ====================
def decode(individual):
    """
    将分段策略展开为逐年策略
    """
    x_e = []
    x_r = []
    for k in range(N_SEG):
        for _ in range(SEGMENT):
            x_e.append(individual[2 * k])
            x_r.append(individual[2 * k + 1])
    return x_e[:T_max], x_r[:T_max]


# ==================== 权重参数 ====================
w_cost = 1.0
w_time = 1e7  # 时间权重大幅提高


def fitness(individual):
    x_e_seq, x_r_seq = decode(individual)

    total_transported = 0
    total_cost = 0
    finish_time = T_max

    for t in range(T_max):
        # 计算失败概率
        P_r = failure_probability(t, P_r_base, beta_r)
        P_e1 = failure_probability(t, P_e1_base, beta_e1)
        P_e2 = failure_probability(t, P_e2_base, beta_e2)

        # 新代码：直接使用计划运输量
        x_e_plan = x_e_seq[t]
        x_r_plan = x_r_seq[t]

        max_elevator_capacity = C0 * (1 - P_e1) * (1 - P_e2)
        max_rocket_capacity = C_r * (1 - P_r)


        penalty = 0
        if x_e_plan > max_elevator_capacity:
            penalty += 10 * (x_e_plan - max_elevator_capacity) / max_elevator_capacity
        if x_r_plan > max_rocket_capacity:
            penalty += 10 * (x_r_plan - max_rocket_capacity) / max_rocket_capacity

        # 实际运输量为计划运输量（约束已通过惩罚体现）
        x_e_actual = x_e_plan
        x_r_actual = x_r_plan

        # 年运输总量
        yearly_mass = x_e_actual + x_r_actual
        total_transported += yearly_mass

        # 计算运输成本
        # 空间电梯成本（不含失败惩罚，失败已通过运输量减少体现）
        c_e = unit_cost_elevator(t)

        # 火箭成本（已包含失败惩罚）
        c_r = unit_cost_rocket(t)

        # 累计总成本
        total_cost += c_e * x_e_actual + c_r * x_r_actual + penalty

        # 检查是否完成运输任务
        if total_transported >= M_total:
            finish_time = t + 1
            break

    # 归一化
    cost_norm = total_cost / (M_total * c_r0)
    time_norm = finish_time / T_max

    # 时间未完成惩罚
    if total_transported < M_total:
        penalty += 20 * (M_total - total_transported) / M_total

    return w_cost * cost_norm + w_time * time_norm + penalty


# ==================== 模拟运输函数（用于灵敏度分析） ====================
def simulate_transport(x_e_seq, x_r_seq, P_r_val=None, P_e1_val=None, P_e2_val=None):
    """
    模拟运输过程，返回总成本和完成时间
    P_r_val, P_e1_val, P_e2_val: 可选的参数值，用于覆盖全局变量
    """
    # 使用提供的参数值或全局默认值
    P_r_use = P_r_val if P_r_val is not None else P_r_base
    P_e1_use = P_e1_val if P_e1_val is not None else P_e1_base
    P_e2_use = P_e2_val if P_e2_val is not None else P_e2_base

    total_transported = 0
    total_cost = 0
    completion_time = T_max

    for t in range(T_max):
        # 计算失败概率（使用提供的参数值）
        P_r = failure_probability(t, P_r_use, beta_r)
        P_e1 = failure_probability(t, P_e1_use, beta_e1)
        P_e2 = failure_probability(t, P_e2_use, beta_e2)

        # ========== 修改点：实际运输量计算 ==========
        # 直接使用计划运输量
        x_e = x_e_seq[t]
        x_r = x_r_seq[t]

        # 检查约束条件
        max_elevator_capacity = C0 * (1 - P_e1) * (1 - P_e2)
        max_rocket_capacity = C_r * (1 - P_r)

        # 如果超过约束，则使用最大可用运力
        if x_e > max_elevator_capacity:
            x_e = max_elevator_capacity
        if x_r > max_rocket_capacity:
            x_r = max_rocket_capacity

        # 年运输总量
        total_transported += x_e + x_r

        # 计算成本
        c_e = unit_cost_elevator(t)
        # 为火箭成本创建临时函数，使用当前参数
        P_r_temp = failure_probability(t, P_r_use, beta_r)
        base_cost = c_r_min + (c_r0 - c_r_min) * (1 + t) ** (-alpha_r)
        c_r = (1 + P_r_temp) * base_cost + P_r_temp * c_punish_r

        total_cost += c_e * x_e + c_r * x_r

        # 检查是否完成任务
        if total_transported >= M_total:
            completion_time = t + 1
            break

    return total_cost, completion_time


# ==================== 单因素灵敏度分析 ====================
def single_factor_sensitivity(best_ind):
    """
    单因素灵敏度分析
    固定其他参数不变，每次只改变一个失败概率参数
    """
    x_e_seq, x_r_seq = decode(best_ind)

    # 参数基础值和变化范围（±50%）
    param_configs = [
        {'name': "P_r", 'base': P_r_base, 'label': 'Rocket Failure Probability'},
        {'name': "P_e1", 'base': P_e1_base, 'label': 'Elevator Subsystem 1 Failure Probability'},
        {'name': "P_e2", 'base': P_e2_base, 'label': 'Elevator Subsystem 2 Failure Probability'}
    ]

    # 每个参数取7个值（线性间隔）
    n_points = 7
    results = {}

    # 获取基准结果（使用所有默认参数）
    baseline_cost, baseline_time = simulate_transport(x_e_seq, x_r_seq)

    print("\n========== Single-Factor Sensitivity Analysis ==========")
    print("Baseline Total Cost: {:.4f} Trillion".format(baseline_cost / 1e12))
    print("Baseline Completion Time: {} years".format(baseline_time))
    print("-" * 80)

    for config in param_configs:
        param_name = config['name']
        base_value = config['base']

        # 生成参数变化范围（±50%）
        param_values = np.linspace(base_value * 0.5, base_value * 1.5, n_points)
        costs = []
        times = []

        print("\nAnalyzing {} ({}):".format(config['label'], param_name))
        print("Value     | Total Cost (Trillion) | Completion Time (years) | Cost Change (%) | Time Change (%)")
        print("-" * 95)

        for i, val in enumerate(param_values):
            # 根据参数名设置对应的参数值
            if param_name == 'P_r':
                cost, time = simulate_transport(x_e_seq, x_r_seq, P_r_val=val)
            elif param_name == 'P_e1':
                cost, time = simulate_transport(x_e_seq, x_r_seq, P_e1_val=val)
            elif param_name == 'P_e2':
                cost, time = simulate_transport(x_e_seq, x_r_seq, P_e2_val=val)

            costs.append(cost)
            times.append(time)

            # 计算变化百分比
            cost_change = ((cost - baseline_cost) / baseline_cost) * 100
            time_change = ((time - baseline_time) / baseline_time) * 100

            print("{:.6f} | {:.4f} | {:24d} | {:.2f} | {:.2f}".format(val, cost / 1e12, time, cost_change, time_change))

        # 计算弹性系数（使用中心差分法）
        # 弹性系数 = (Δ输出/输出) / (Δ输入/输入)
        baseline_idx = n_points // 2  # 中间点是基准值

        # 成本弹性系数
        if 0 < baseline_idx < n_points - 1:
            # 使用中心差分
            delta_cost = (costs[baseline_idx + 1] - costs[baseline_idx - 1]) / 2
            delta_param = (param_values[baseline_idx + 1] - param_values[baseline_idx - 1]) / 2
        else:
            # 使用向前或向后差分
            delta_cost = costs[-1] - costs[0]
            delta_param = param_values[-1] - param_values[0]

        cost_elasticity = (delta_cost / baseline_cost) / (delta_param / base_value)

        # 时间弹性系数
        if 0 < baseline_idx < n_points - 1:
            delta_time = (times[baseline_idx + 1] - times[baseline_idx - 1]) / 2
        else:
            delta_time = times[-1] - times[0]

        time_elasticity = (delta_time / baseline_time) / (delta_param / base_value)

        results[param_name] = {
            'values': param_values,
            'costs': costs,
            'times': times,
            'cost_elasticity': cost_elasticity,
            'time_elasticity': time_elasticity,
            'label': config['label']
        }

        print("\n{} Elasticities:".format(config['label']))
        print("  Cost Elasticity: {:.4f}".format(cost_elasticity))
        print("  Time Elasticity: {:.4f}".format(time_elasticity))

        # 判断敏感程度
        cost_sensitivity = "High" if abs(cost_elasticity) > 1 else ("Medium" if abs(cost_elasticity) > 0.5 else "Low")
        time_sensitivity = "High" if abs(time_elasticity) > 1 else ("Medium" if abs(time_elasticity) > 0.5 else "Low")

        print("  Cost Sensitivity: {}".format(cost_sensitivity))
        print("  Time Sensitivity: {}".format(time_sensitivity))

    # 可视化单因素灵敏度分析结果
    plot_single_factor_results(results, baseline_cost, baseline_time)

    return results


def plot_single_factor_results(results, baseline_cost, baseline_time):
    """
    绘制单因素灵敏度分析结果
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    param_names = ['P_r', 'P_e1', 'P_e2']
    colors = ['red', 'blue', 'green']

    for i, param_name in enumerate(param_names):
        if param_name not in results:
            continue

        data = results[param_name]
        param_values = data['values']
        costs = np.array(data['costs']) / 1e12  # 转换为万亿
        times = data['times']

        # 计算百分比变化
        baseline_idx = len(param_values) // 2
        cost_changes = ((costs - costs[baseline_idx]) / costs[baseline_idx]) * 100
        time_changes = ((np.array(times) - times[baseline_idx]) / times[baseline_idx]) * 100

        # 绘制成本变化
        ax1 = axes[0, i]
        ax1.plot(param_values, cost_changes, 'o-', color=colors[i], linewidth=2, markersize=8)
        ax1.axvline(x=param_values[baseline_idx], color='gray', linestyle='--', alpha=0.5, label='Baseline')
        ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax1.set_xlabel('{} Value'.format(latex_map.get(param_name, param_name)), fontsize=12, fontname="Times New Roman")
        ax1.set_ylabel('Cost Change (%)', fontsize=12, fontname="Times New Roman")
        ax1.set_title('Cost Sensitivity to {}'.format(data["label"]),
                      fontsize=14, fontname="Times New Roman", fontweight="bold")
        ax1.grid(True, alpha=0.3)
        ax1.legend()

        # 添加弹性系数标注
        ax1.text(0.05, 0.95, 'Elasticity: {:.3f}'.format(data["cost_elasticity"]),
                 transform=ax1.transAxes, fontsize=10, fontname="Times New Roman",
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

        # 绘制时间变化
        ax2 = axes[1, i]
        ax2.plot(param_values, time_changes, 's-', color=colors[i], linewidth=2, markersize=8)
        ax2.axvline(x=param_values[baseline_idx], color='gray', linestyle='--', alpha=0.5, label='Baseline')
        ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
        ax2.set_xlabel('{} Value'.format(latex_map.get(param_name, param_name)), fontsize=12, fontname="Times New Roman")
        ax2.set_ylabel('Time Change (%)', fontsize=12, fontname="Times New Roman")
        ax2.set_title('Time Sensitivity to {}'.format(data["label"]),
                      fontsize=14, fontname="Times New Roman", fontweight="bold")
        ax2.grid(True, alpha=0.3)
        ax2.legend()

        # 添加弹性系数标注
        ax2.text(0.05, 0.95, 'Elasticity: {:.3f}'.format(data["time_elasticity"]),
                 transform=ax2.transAxes, fontsize=10, fontname="Times New Roman",
                 verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    plt.show()

    # 绘制汇总对比图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # 成本弹性系数对比
    param_labels = [results[p]['label'] for p in param_names if p in results]
    cost_elasticities = [results[p]['cost_elasticity'] for p in param_names if p in results]
    time_elasticities = [results[p]['time_elasticity'] for p in param_names if p in results]

    x = np.arange(len(param_labels))
    width = 0.35

    bars1 = ax1.bar(x - width / 2, cost_elasticities, width, label='Cost Elasticity', color='skyblue')
    ax1.set_xlabel('Parameter', fontsize=12, fontname="Times New Roman")
    ax1.set_ylabel('Elasticity Coefficient', fontsize=12, fontname="Times New Roman")
    ax1.set_title('Cost Elasticity Comparison', fontsize=14, fontname="Times New Roman", fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([label[:15] + '...' if len(label) > 15 else label for label in param_labels],
                        fontname="Times New Roman")
    ax1.axhline(y=0, color='black', linewidth=0.8)
    ax1.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='High Sensitivity Threshold')
    ax1.axhline(y=-1, color='red', linestyle='--', alpha=0.5)
    ax1.legend()

    # 在柱状图上添加数值
    for i, v in enumerate(cost_elasticities):
        ax1.text(i - width / 2, v + (0.1 if v >= 0 else -0.15), f'{v:.3f}',
                 ha='center', va='bottom' if v >= 0 else 'top', fontname="Times New Roman")

    # 时间弹性系数对比
    bars2 = ax2.bar(x - width / 2, time_elasticities, width, label='Time Elasticity', color='lightcoral')
    ax2.set_xlabel('Parameter', fontsize=12, fontname="Times New Roman")
    ax2.set_ylabel('Elasticity Coefficient', fontsize=12, fontname="Times New Roman")
    ax2.set_title('Time Elasticity Comparison', fontsize=14, fontname="Times New Roman", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([label[:15] + '...' if len(label) > 15 else label for label in param_labels],
                        fontname="Times New Roman")
    ax2.axhline(y=0, color='black', linewidth=0.8)
    ax2.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='High Sensitivity Threshold')
    ax2.axhline(y=-1, color='red', linestyle='--', alpha=0.5)
    ax2.legend()

    # 在柱状图上添加数值
    for i, v in enumerate(time_elasticities):
        ax2.text(i - width / 2, v + (0.1 if v >= 0 else -0.15), f'{v:.3f}',
                 ha='center', va='bottom' if v >= 0 else 'top', fontname="Times New Roman")

    plt.tight_layout()
    plt.show()


# ==================== 双因素灵敏度分析 ====================
def two_factor_sensitivity(best_ind):
    """
    双因素灵敏度分析
    同时改变两个参数，分析交互效应
    """
    x_e_seq, x_r_seq = decode(best_ind)

    # 参数对组合
    param_pairs = [
        ('P_r', 'P_e1', 'Rocket vs Elevator Subsystem 1'),
        ('P_r', 'P_e2', 'Rocket vs Elevator Subsystem 2'),
        ('P_e1', 'P_e2', 'Elevator Subsystem 1 vs Subsystem 2')
    ]

    # 每个参数取5个值（±50%）
    n_points = 5

    for i, (param1, param2, title) in enumerate(param_pairs):
        print(f"\n========== Two-Factor Sensitivity Analysis: {title} ==========")

        # 获取参数基础值
        if param1 == 'P_r':
            base1 = P_r_base
        elif param1 == 'P_e1':
            base1 = P_e1_base
        elif param1 == 'P_e2':
            base1 = P_e2_base

        if param2 == 'P_r':
            base2 = P_r_base
        elif param2 == 'P_e1':
            base2 = P_e1_base
        elif param2 == 'P_e2':
            base2 = P_e2_base

        # 生成参数网格
        param1_values = np.linspace(base1 * 0.5, base1 * 1.5, n_points)
        param2_values = np.linspace(base2 * 0.5, base2 * 1.5, n_points)

        # 创建网格
        X, Y = np.meshgrid(param1_values, param2_values)
        Z_cost = np.zeros_like(X)
        Z_time = np.zeros_like(X)

        # 计算每个参数组合的结果
        for i in range(n_points):
            for j in range(n_points):
                # 设置参数值
                kwargs = {}
                if param1 == 'P_r':
                    kwargs['P_r_val'] = X[i, j]
                elif param1 == 'P_e1':
                    kwargs['P_e1_val'] = X[i, j]
                elif param1 == 'P_e2':
                    kwargs['P_e2_val'] = X[i, j]

                if param2 == 'P_r':
                    kwargs['P_r_val'] = Y[i, j]
                elif param2 == 'P_e1':
                    kwargs['P_e1_val'] = Y[i, j]
                elif param2 == 'P_e2':
                    kwargs['P_e2_val'] = Y[i, j]

                # 模拟运输
                cost, time = simulate_transport(x_e_seq, x_r_seq, **kwargs)
                Z_cost[i, j] = cost / 1e12  # 转换为万亿
                Z_time[i, j] = time

        # 绘制响应面
        plot_response_surface(X, Y, Z_cost, Z_time, param1, param2, title)


def plot_response_surface(X, Y, Z_cost, Z_time, param1, param2, title):
    """
    绘制响应面图
    """
    fig = plt.figure(figsize=(14, 6))

    # 总成本响应面
    ax1 = fig.add_subplot(121, projection='3d')
    surf1 = ax1.plot_surface(X, Y, Z_cost, cmap='viridis', alpha=0.8)
    ax1.set_xlabel(latex_map.get(param1, param1), fontsize=10, fontname="Times New Roman")
    ax1.set_ylabel(latex_map.get(param2, param2), fontsize=10, fontname="Times New Roman")
    ax1.set_zlabel('Total Cost (Trillion)', fontsize=10, fontname="Times New Roman")
    ax1.set_title(f'Cost Response Surface: {title}',
                  fontsize=12, fontname="Times New Roman", fontweight="bold")
    fig.colorbar(surf1, ax=ax1, shrink=0.5, aspect=5)

    # 完成时间响应面
    ax2 = fig.add_subplot(122, projection='3d')
    surf2 = ax2.plot_surface(X, Y, Z_time, cmap='plasma', alpha=0.8)
    ax2.set_xlabel(latex_map.get(param1, param1), fontsize=10, fontname="Times New Roman")
    ax2.set_ylabel(latex_map.get(param2, param2), fontsize=10, fontname="Times New Roman")
    ax2.set_zlabel('Completion Time (years)', fontsize=10, fontname="Times New Roman")
    ax2.set_title(f'Time Response Surface: {title}',
                  fontsize=12, fontname="Times New Roman", fontweight="bold")
    fig.colorbar(surf2, ax=ax2, shrink=0.5, aspect=5)

    plt.tight_layout()
    plt.show()

    # 绘制等高线图
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 总成本等高线
    contour1 = axes[0].contourf(X, Y, Z_cost, 20, cmap='viridis')
    axes[0].set_xlabel(latex_map.get(param1, param1), fontsize=12, fontname="Times New Roman")
    axes[0].set_ylabel(latex_map.get(param2, param2), fontsize=12, fontname="Times New Roman")
    axes[0].set_title(f'Cost Contour: {title}',
                      fontsize=14, fontname="Times New Roman", fontweight="bold")
    fig.colorbar(contour1, ax=axes[0], label='Total Cost (Trillion)')

    # 标记基准点
    if param1 == 'P_r':
        base_x = P_r_base
    elif param1 == 'P_e1':
        base_x = P_e1_base
    elif param1 == 'P_e2':
        base_x = P_e2_base

    if param2 == 'P_r':
        base_y = P_r_base
    elif param2 == 'P_e1':
        base_y = P_e1_base
    elif param2 == 'P_e2':
        base_y = P_e2_base

    axes[0].plot(base_x, base_y, 'ro', markersize=10, label='Baseline')
    axes[0].legend()

    # 完成时间等高线
    contour2 = axes[1].contourf(X, Y, Z_time, 20, cmap='plasma')
    axes[1].set_xlabel(latex_map.get(param1, param1), fontsize=12, fontname="Times New Roman")
    axes[1].set_ylabel(latex_map.get(param2, param2), fontsize=12, fontname="Times New Roman")
    axes[1].set_title(f'Time Contour: {title}',
                      fontsize=14, fontname="Times New Roman", fontweight="bold")
    fig.colorbar(contour2, ax=axes[1], label='Completion Time (years)')

    # 标记基准点
    axes[1].plot(base_x, base_y, 'ro', markersize=10, label='Baseline')
    axes[1].legend()

    plt.tight_layout()
    plt.show()


# ==================== 绘图函数 ====================
def plot_schedule(best_ind):
    """
    分别绘制：
    1. 年度运输量变化图
    2. 年度运输成本变化图
    3. 失败概率变化图
    """
    x_e_seq, x_r_seq = decode(best_ind)

    # 计算每年的运输量、成本和失败概率
    years = []
    elevator_mass = []
    rocket_mass = []
    elevator_cost = []
    rocket_cost = []
    P_r_values = []
    P_e1_values = []
    P_e2_values = []
    total_mass = 0

    for t in range(T_max):
        # 计算失败概率
        P_r = failure_probability(t, P_r_base, beta_r)
        P_e1 = failure_probability(t, P_e1_base, beta_e1)
        P_e2 = failure_probability(t, P_e2_base, beta_e2)

        # 计算实际运输量
        x_e = min((1 - P_e1) * (1 - P_e2) * x_e_seq[t], C0)
        x_r = min((1 - P_r) * x_r_seq[t], C_r)

        # 计算成本
        c_e = unit_cost_elevator(t)
        c_r = unit_cost_rocket(t)

        years.append(start_year + t)
        elevator_mass.append(x_e)
        rocket_mass.append(x_r)
        elevator_cost.append(c_e * x_e / 1e12)  # trillion
        rocket_cost.append(c_r * x_r / 1e12)  # trillion
        P_r_values.append(P_r * 100)  # 转换为百分比
        P_e1_values.append(P_e1 * 100)
        P_e2_values.append(P_e2 * 100)

        total_mass += x_e + x_r
        if total_mass >= M_total:
            break

    # ==================== 图1：运输量 ====================
    plt.figure(figsize=(10, 5))
    plt.plot(years, elevator_mass, linewidth=2, label="Space Elevator")
    plt.plot(years, rocket_mass, linewidth=2, linestyle="--", label="Rocket System")

    plt.xlabel("Year", fontsize=12, fontname="Times New Roman")
    plt.ylabel("Annual Transport Mass (ton)", fontsize=12, fontname="Times New Roman")
    plt.title("Annual Transport Mass by System (with Failure Probabilities)",
              fontsize=14, fontname="Times New Roman", fontweight="bold")

    plt.grid(True, alpha=0.3)
    plt.legend(framealpha=0.9)
    plt.tight_layout()
    plt.show()

    # ==================== 图2：运输成本 ====================
    plt.figure(figsize=(10, 5))
    plt.plot(years, elevator_cost, linewidth=2, label="Space Elevator Cost")
    plt.plot(years, rocket_cost, linewidth=2, linestyle="--", label="Rocket System Cost")

    plt.xlabel("Year", fontsize=12, fontname="Times New Roman")
    plt.ylabel("Annual Cost (Trillion)", fontsize=12, fontname="Times New Roman")
    plt.title("Annual Transport Cost by System (with Failure Penalties)",
              fontsize=14, fontname="Times New Roman", fontweight="bold")

    plt.grid(True, alpha=0.3)
    plt.legend(framealpha=0.9)
    plt.tight_layout()
    plt.show()

    # ==================== 图3：失败概率变化 ====================
    plt.figure(figsize=(10, 5))
    plt.plot(years, P_r_values, linewidth=2, label="Rocket Failure Probability")
    plt.plot(years, P_e1_values, linewidth=2, linestyle="--", label="Elevator Subsystem 1 Failure Probability")
    plt.plot(years, P_e2_values, linewidth=2, linestyle=":", label="Elevator Subsystem 2 Failure Probability")

    plt.xlabel("Year", fontsize=12, fontname="Times New Roman")
    plt.ylabel("Failure Probability (%)", fontsize=12, fontname="Times New Roman")
    plt.title("Failure Probability Trends Over Time",
              fontsize=14, fontname="Times New Roman", fontweight="bold")

    plt.grid(True, alpha=0.3)
    plt.legend(framealpha=0.9)
    plt.tight_layout()
    plt.show()

    # 返回统计数据
    stats = {
        "years": years,
        "elevator_mass": elevator_mass,
        "rocket_mass": rocket_mass,
        "elevator_cost": elevator_cost,
        "rocket_cost": rocket_cost,
        "failure_probabilities": {
            "rocket": P_r_values,
            "elevator_subsystem1": P_e1_values,
            "elevator_subsystem2": P_e2_values
        },
        "completion_year": years[-1],
        "total_elevator_mass": sum(elevator_mass),
        "total_rocket_mass": sum(rocket_mass),
        "total_elevator_cost": sum(elevator_cost),
        "total_rocket_cost": sum(rocket_cost)
    }

    return stats


# ==================== 初始化种群 ====================
def initialize_population():
    population = []
    for _ in range(population_size):
        individual = []
        for _ in range(N_SEG):
            individual.append(random.uniform(0, C0))  # x_e
            individual.append(random.uniform(0, C_r))  # x_r
        population.append(individual)
    return population


# ==================== 选择 ====================
def select_parents(population, fitnesses):
    inv_fitness = [1.0 / (f + 1e-8) for f in fitnesses]
    total = sum(inv_fitness)
    probs = [f / total for f in inv_fitness]
    return random.choices(population, probs, k=2)


# ==================== 交叉 ====================
def crossover(p1, p2):
    if random.random() < crossover_rate:
        point = random.randint(1, len(p1) - 1)
        c1 = p1[:point] + p2[point:]
        c2 = p2[:point] + p1[point:]
        return c1, c2
    return p1[:], p2[:]


# ==================== 变异 ====================
def mutate(individual, mutation_rate):
    for i in range(len(individual)):
        if random.random() < mutation_rate:
            if i % 2 == 0:
                individual[i] = random.uniform(0, C0)
            else:
                individual[i] = random.uniform(0, C_r)
    return individual


# ==================== 主算法 ====================
def genetic_algorithm():
    population = initialize_population()

    for gen in range(generations):
        mutation_rate = get_mutation_rate(gen)
        fitnesses = [fitness(ind) for ind in population]

        # 精英保留
        elite_indices = np.argsort(fitnesses)[:elite_size]
        elites = [population[i] for i in elite_indices]

        new_population = elites[:]

        while len(new_population) < population_size:
            p1, p2 = select_parents(population, fitnesses)
            c1, c2 = crossover(p1, p2)
            c1 = mutate(c1, mutation_rate)
            c2 = mutate(c2, mutation_rate)

            new_population.append(c1)
            if len(new_population) < population_size:
                new_population.append(c2)

        population = new_population

        if gen % 20 == 0:
            best_val = min(fitnesses)
            print("Generation {:4d} | Best Fitness = {:.6f} | Mutation Rate = {:.4f}".format(
                gen, best_val, mutation_rate))

    # 最优解
    final_fitnesses = [fitness(ind) for ind in population]
    best_idx = np.argmin(final_fitnesses)
    best_ind = population[best_idx]

    return best_ind, final_fitnesses[best_idx]


def print_schedule(best_ind):
    x_e_seq, x_r_seq = decode(best_ind)

    total_mass = 0
    total_cost = 0

    print("\n========== Optimized Transport Plan ==========")
    print(
        "Year | Elevator(ton) | Rocket(ton) | Yearly Cost (Trillion) | Cumulative Mass (t) | Cumulative Cost (Trillion)")
    print("-" * 95)

    for t in range(T_max):
        # 计算失败概率
        P_r = failure_probability(t, P_r_base, beta_r)
        P_e1 = failure_probability(t, P_e1_base, beta_e1)
        P_e2 = failure_probability(t, P_e2_base, beta_e2)

        # 计算实际运输量
        x_e = min((1 - P_e1) * (1 - P_e2) * x_e_seq[t], C0)
        x_r = min((1 - P_r) * x_r_seq[t], C_r)

        # 计算成本
        c_e = unit_cost_elevator(t)
        c_r = unit_cost_rocket(t)

        # 本年花费
        year_cost = c_e * x_e + c_r * x_r

        # 累计
        total_mass += x_e + x_r
        total_cost += year_cost

        print("{:4d} | {:.4f} | {:.4f} | {:.4f} | {:.2f} | {:.4f}".format(
            start_year + t, x_e, x_r, year_cost / 1e12, total_mass, total_cost / 1e12))

        if total_mass >= M_total:
            print("\n>>> Construction completed in year {}".format(start_year + t))
            print(">>> Total Transported Mass: {:.4f} tons".format(total_mass))
            print(">>> Total Cost: {:.4f} Trillion".format(total_cost / 1e12))
            print(">>> Final Rocket Failure Probability: {:.4f}%".format(P_r * 100))
            print(">>> Final Elevator Subsystem 1 Failure Probability: {:.4f}%".format(P_e1 * 100))
            print(">>> Final Elevator Subsystem 2 Failure Probability: {:.4f}%".format(P_e2 * 100))
            break


# ==================== 主程序 ====================
if __name__ == "__main__":
    print("Running Genetic Algorithm Optimization with Failure Probability Model...\n")
    print("Failure Probability Parameters:")
    print(f"  Rocket: base={P_r_base}, beta={beta_r}, punishment={c_punish_r}")
    print(f"  Elevator Subsystem 1: base={P_e1_base}, beta={beta_e1}, punishment={c_punish_e1}")
    print(f"  Elevator Subsystem 2: base={P_e2_base}, beta={beta_e2}, punishment={c_punish_e2}\n")

    best_solution, best_fit = genetic_algorithm()

    print("\n========== Optimization Result ==========")
    print("Best Fitness Value: {:.6f}".format(best_fit))

    print_schedule(best_solution)

    # 绘制图表
    print("\nGenerating plots...")
    stats = plot_schedule(best_solution)
    with open("./data/q1.json", "w", encoding='utf-8') as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    # 打印统计摘要
    print("\n========== Summary Statistics ==========")
    print("Completion Year: {}".format(stats['completion_year']))
    print("Total Mass Transported by Space Elevator: {:.2f} tons".format(stats['total_elevator_mass']))
    print("Total Mass Transported by Rocket System: {:.2f} tons".format(stats['total_rocket_mass']))
    print("Total Cost of Space Elevator: {:.4f} Trillion".format(stats['total_elevator_cost']))
    print("Total Cost of Rocket System: {:.4f} Trillion".format(stats['total_rocket_cost']))
    print("Final Failure Probabilities:")
    print(f"  Rocket: {stats['failure_probabilities']['rocket'][-1]:.4f}%")
    print(f"  Elevator Subsystem 1: {stats['failure_probabilities']['elevator_subsystem1'][-1]:.4f}%")
    print(f"  Elevator Subsystem 2: {stats['failure_probabilities']['elevator_subsystem2'][-1]:.4f}%")

    # ==================== 灵敏度分析 ====================
    print("\n" + "=" * 80)
    print("PERFORMING SENSITIVITY ANALYSIS")
    print("=" * 80)

    # 单因素灵敏度分析
    single_results = single_factor_sensitivity(best_solution)

    # 双因素灵敏度分析
    two_factor_sensitivity(best_solution)