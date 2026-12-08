import matplotlib.pyplot as plt
import numpy as np
import random
import json
import math

# ----------------- LCA lunar transport module (inserted) -----------------
# LCA functions for annual rocket transport to the Moon.
# NOTE: Placeholder CF/EF values are provided for prototyping.
# Replace with validated LCA database values (ReCiPe, Ecoinvent) for final analysis.

g0 = 9.80665  # m/s^2
DELTA_V_SURFACE_TO_TLI = 11200.0  # m/s, engineering approx

ISP = {
    "RP1_LOX": 350.0,
    "LH2_LOX": 450.0,
    "Solid_AP": 260.0
}

EMISSION_FAC = {
    "RP1_LOX": {"CO2": 3.15, "H2O": 1.5, "NOx": 0.02, "CH4": 1e-4, "BC": 1e-4, "HCl": 0.0},
    "LH2_LOX": {"CO2": 0.0, "H2O": 0.125, "NOx": 0.01, "CH4": 0.0, "BC": 0.0, "HCl": 0.0},
    "Solid_AP": {"CO2": 0.7, "H2O": 0.5, "NOx": 0.05, "CH4": 0.0, "BC": 0.01, "HCl": 0.4}
}

ALT_MULT = {"CO2": 1.0, "H2O": 2.0, "NOx": 2.0, "BC": 10.0, "HCl": 1.0, "CH4": 1.0}

CF_GWP = {"CO2": 1.0, "CH4": 28.0, "N2O": 265.0, "NOx": 3.0, "H2O": 0.5, "BC": 1000.0, "HCl": 0.0}
CF_ODP = {"HCl": 0.02, "CO2": 0.0, "CH4": 0.0, "NOx": 0.0, "H2O": 0.0, "BC": 0.0}
CF_ADP_MAT = {"Al": 0.01, "Ti": 0.03, "CFRP": 0.05, "RE": 0.7, "NbTa": 0.5}

MAT_SHARE = {"Al": 0.60, "Ti": 0.10, "CFRP": 0.20, "RE": 0.03, "NbTa": 0.07}

# weights (defaults; treat as scenario parameters)
w_gwp_default, w_odp_default, w_adp_default = 0.7, 0.2, 0.1

PAYLOAD_MAX_KG = 150e3  # 150 tonnes


def compute_number_of_launches(annual_payload_kg, payload_per_launch_kg):
    if payload_per_launch_kg <= 0.0:
        raise ValueError("payload_per_launch_kg must be positive")
    p = max(0.0, min(PAYLOAD_MAX_KG, payload_per_launch_kg))
    n_launches = math.ceil(annual_payload_kg / p) if annual_payload_kg > 0 else 0
    payloads = []
    for i in range(n_launches):
        remaining = annual_payload_kg - i * p
        payload_i = min(p, max(0.0, remaining))
        payloads.append(payload_i)
    return n_launches, payloads


def estimate_fuel_single_shot(m_payload_kg, isp, delta_v=DELTA_V_SURFACE_TO_TLI, k_struct=2.0, reuse_n=1.0):
    if m_payload_kg <= 0.0:
        return 0.0, 0.0
    R = math.exp(delta_v / (isp * g0))
    m_struct = k_struct * m_payload_kg
    m_fuel = (R - 1.0) * (m_payload_kg + m_struct)
    m_struct_eq = m_struct / max(1.0, reuse_n)
    return m_fuel, m_struct_eq


def annual_env_for_lunar_transport(annual_payload_kg, payload_per_launch_kg, prop="RP1_LOX",
                                   delta_v=DELTA_V_SURFACE_TO_TLI, k_struct=2.0, reuse_n=1.0,
                                   w_gwp=None, w_odp=None, w_adp=None):
    if w_gwp is None: w_gwp = w_gwp_default
    if w_odp is None: w_odp = w_odp_default
    if w_adp is None: w_adp = w_adp_default

    n_launches, payloads = compute_number_of_launches(annual_payload_kg, payload_per_launch_kg)
    totals = {"n_launches": n_launches, "annual_payload_kg": annual_payload_kg,
              "total_fuel_kg": 0.0, "total_struct_eq_kg": 0.0,
              "GWP_kgCO2eq": 0.0, "ODP_CFC11eq": 0.0, "ADP_Sb_eq": 0.0, "E_t": 0.0, "per_launch": []}
    isp = ISP.get(prop, 350.0)
    ef = EMISSION_FAC.get(prop, EMISSION_FAC["RP1_LOX"])
    for p_kg in payloads:
        m_fuel_kg, m_struct_eq_kg = estimate_fuel_single_shot(p_kg, isp, delta_v, k_struct, reuse_n)
        emis = {}
        for pol, fac in ef.items():
            emis[pol] = fac * m_fuel_kg
        GWP_total = 0.0
        for pol, mass in emis.items():
            cf = CF_GWP.get(pol, 0.0) * ALT_MULT.get(pol, 1.0)
            GWP_total += mass * cf
        ODP_total = 0.0
        for pol, mass in emis.items():
            ODP_total += mass * CF_ODP.get(pol, 0.0)
        ADP_total = 0.0
        for mat, share in MAT_SHARE.items():
            m_mat = m_struct_eq_kg * share
            ADP_total += m_mat * CF_ADP_MAT.get(mat, 0.0)
        E_launch = w_gwp * GWP_total + w_odp * ODP_total + w_adp * ADP_total

        totals["total_fuel_kg"] += m_fuel_kg
        totals["total_struct_eq_kg"] += m_struct_eq_kg
        totals["GWP_kgCO2eq"] += GWP_total
        totals["ODP_CFC11eq"] += ODP_total
        totals["ADP_Sb_eq"] += ADP_total
        totals["E_t"] += E_launch

        totals["per_launch"].append({"payload_kg": p_kg, "m_fuel_kg": m_fuel_kg, "m_struct_eq_kg": m_struct_eq_kg,
                                     "emis": emis, "GWP_kgCO2eq": GWP_total, "ODP_CFC11eq": ODP_total,
                                     "ADP_Sb_eq": ADP_total, "E_launch": E_launch})
    return totals


# ----------------- end LCA module -----------------

from mpl_toolkits.mplot3d import Axes3D

# 设置中文字体和字体大小
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# ==================== 参数设置 ====================
M_total = 1e8  # 总需求物资（吨）
N_e = 3
C_e = 179000
C0 = N_e * C_e  # 空间电梯年最大运载能力
C_r = 500000  # 火箭系统年最大运载能力（吨）

# 成本参数
c_e0, c_r0 = 200000, 1000000  # 单位：美元/吨
c_e_min, c_r_min = 50000, 200000  # 单位：美元/吨
alpha_e, alpha_r = 0.08, 0.08

T_max = 10000
SEGMENT = 100
N_SEG = T_max // SEGMENT

# 遗传算法参数
population_size = 300
generations = 1000
crossover_rate = 0.8
mutation_rate = 0.15


# ==================== 成本函数 ====================
def unit_cost(t, c0, c_min, alpha):
    """计算单位运输成本，考虑技术进步"""
    return c_min + (c0 - c_min) * (1 + t) ** (-alpha)


# ==================== 解码函数 ====================
def decode(ind):
    """将决策变量解码为每年的运输量"""
    x_e, x_r = [], []
    for k in range(N_SEG):
        for _ in range(SEGMENT):
            x_e.append(min(ind[2 * k], C0))  # 空间电梯运输量，不超过容量
            x_r.append(min(ind[2 * k + 1], C_r))  # 火箭运输量，不超过容量
    return x_e[:T_max], x_r[:T_max]


# ==================== 评估函数（返回实际值，非归一化） ====================
def evaluate_actual(ind):
    """评估函数，返回实际值（非归一化）"""
    x_e_seq, x_r_seq = decode(ind)

    total_transported = 0
    total_cost = 0  # 美元
    yearly_masses = []
    yearly_rocket_masses = []  # 新增：记录每年火箭运输量
    finish_time = T_max

    # 计算每年的运输和成本
    yearly_data = []

    for t in range(T_max):
        x_e = x_e_seq[t]
        x_r = x_r_seq[t]

        yearly_mass = x_e + x_r
        yearly_masses.append(yearly_mass)
        yearly_rocket_masses.append(x_r)  # 记录火箭运输量
        total_transported += yearly_mass

        # 计算单位成本
        c_e = unit_cost(t, c_e0, c_e_min, alpha_e)  # 美元/吨
        c_r = unit_cost(t, c_r0, c_r_min, alpha_r)  # 美元/吨

        # 计算年成本
        year_cost_e = c_e * x_e  # 空间电梯年成本，美元
        year_cost_r = c_r * x_r  # 火箭年成本，美元
        year_total_cost = year_cost_e + year_cost_r

        total_cost += year_total_cost

        # 记录每年的详细数据
        yearly_data.append({
            'year': 2050 + t,
            'elevator_mass': x_e,
            'rocket_mass': x_r,
            'total_mass': yearly_mass,
            'elevator_cost': year_cost_e,
            'rocket_cost': year_cost_r,
            'total_cost': year_total_cost,
            'unit_cost_elevator': c_e,
            'unit_cost_rocket': c_r
        })

        # 检查是否完成
        if total_transported >= M_total and finish_time == T_max:
            finish_time = t + 1  # 第t年完成（从0开始计数）
            break

    # 如果未完成，给予惩罚
    if total_transported < M_total:
        missing_ratio = (M_total - total_transported) / M_total
        total_cost *= (1 + missing_ratio * 5)  # 惩罚系数
        finish_time = T_max

    # 计算运输分布均匀性
    if yearly_masses:
        yearly_masses = yearly_masses[:finish_time]
        if len(yearly_masses) > 1:
            mean_mass = np.mean(yearly_masses)
            std_mass = np.std(yearly_masses)
            if mean_mass > 0:
                cv = std_mass / mean_mass  # 变异系数
                uniformity = np.exp(-cv)  # 均匀性指标，值越大越均匀
            else:
                uniformity = 0.5
        else:
            uniformity = 0.5
    else:
        uniformity = 0.0

    # 计算火箭运输总量（用于环境评估）
    rocket_yearly_masses = yearly_rocket_masses[:finish_time] if finish_time < T_max else yearly_rocket_masses
    total_rocket_mass = sum(rocket_yearly_masses)  # 总火箭运输量（吨）
    avg_annual_rocket_mass = total_rocket_mass / max(1, finish_time)  # 年平均火箭运输量（吨）

    return {
        'total_cost': total_cost,  # 美元
        'finish_time': finish_time,  # 年
        'uniformity': uniformity,  # 无量纲
        'yearly_data': yearly_data,  # 每年的详细数据
        'total_transported': total_transported,  # 总运输量
        # 新增：用于环境评估的数据
        'total_rocket_mass_kg': total_rocket_mass * 1000,  # 总火箭运输量（kg）
        'avg_annual_rocket_mass_kg': avg_annual_rocket_mass * 1000,  # 年平均火箭运输量（kg）
        'yearly_rocket_masses': rocket_yearly_masses  # 每年火箭运输量（吨）
    }


# ==================== 评估函数（用于遗传算法，归一化） ====================
def evaluate_normalized(ind):
    """用于遗传算法的评估函数，返回归一化值"""
    result = evaluate_actual(ind)

    # 提取成本和时间
    cost = result['total_cost']
    time = result['finish_time']

    # 提取火箭运输数据并计算环境影响
    avg_annual_rocket_mass_kg = result['avg_annual_rocket_mass_kg']
    payload_per_launch_kg = 150000  # 默认150吨/次

    # 计算环境指标
    lca_result = annual_env_for_lunar_transport(
        avg_annual_rocket_mass_kg,
        payload_per_launch_kg,
        prop="RP1_LOX",  # 默认使用RP1_LOX推进剂
        delta_v=DELTA_V_SURFACE_TO_TLI,
        k_struct=2.0,
        reuse_n=1.0
    )

    env_impact = lca_result['E_t']

    # 归一化：使用与帕累托.py一致的简单归一化方法
    cost_norm = cost / (M_total * c_r0)  # 参考值
    time_norm = time / T_max
    env_norm = env_impact / (M_total * 1000) if M_total > 0 else 0  # 参考值

    return cost_norm, time_norm, env_norm


def dominates(a, b):
    """最小化问题：三个目标都是越小越好"""
    better_in_all = all(a_i <= b_i for a_i, b_i in zip(a, b))
    better_in_one = any(a_i < b_i for a_i, b_i in zip(a, b))
    return better_in_all and better_in_one


# ==================== 非支配排序 ====================
def non_dominated_sort(pop, fitnesses):
    n = len(pop)
    dominates_list = [[] for _ in range(n)]
    dominated_count = [0] * n
    fronts = []

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(fitnesses[i], fitnesses[j]):
                dominates_list[i].append(j)
            elif dominates(fitnesses[j], fitnesses[i]):
                dominated_count[i] += 1

    front = [i for i in range(n) if dominated_count[i] == 0]
    rank = [0] * n
    current_rank = 1

    while front:
        fronts.append(front)
        next_front = []
        for i in front:
            rank[i] = current_rank
            for j in dominates_list[i]:
                dominated_count[j] -= 1
                if dominated_count[j] == 0:
                    next_front.append(j)
        front = next_front
        current_rank += 1

    return rank, fronts


# ==================== 拥挤度 ====================
def crowding_distance(fitnesses, front):
    n_obj = len(fitnesses[0])
    distances = [0] * len(front)
    if len(front) == 0:
        return distances

    for m in range(n_obj):
        sorted_indices = sorted(range(len(front)), key=lambda i: fitnesses[front[i]][m])
        sorted_fitness = [fitnesses[front[i]][m] for i in sorted_indices]

        distances[sorted_indices[0]] = float('inf')
        distances[sorted_indices[-1]] = float('inf')

        f_min = sorted_fitness[0]
        f_max = sorted_fitness[-1]

        if f_max - f_min < 1e-10:
            continue

        for i in range(1, len(sorted_indices) - 1):
            prev_idx = sorted_indices[i - 1]
            current_idx = sorted_indices[i]
            next_idx = sorted_indices[i + 1]

            prev_fit = fitnesses[front[prev_idx]][m]
            next_fit = fitnesses[front[next_idx]][m]

            distances[current_idx] += (next_fit - prev_fit) / (f_max - f_min)

    return distances


# ==================== NSGA-II算法 ====================
def nsga2():
    population = []
    for _ in range(population_size):
        individual = []
        for _ in range(N_SEG):
            individual.append(random.uniform(0, C0))
            individual.append(random.uniform(0, C_r))
        population.append(individual)

    pareto_history = []

    for gen in range(generations):
        # 评估所有个体（使用归一化值）
        fitnesses = [evaluate_normalized(ind) for ind in population]
        rank, fronts = non_dominated_sort(population, fitnesses)
        selected = []

        # 锦标赛选择
        while len(selected) < population_size:
            candidates = random.sample(range(len(population)), 3)
            best = candidates[0]
            for i in candidates[1:]:
                if rank[i] < rank[best]:
                    best = i
                elif rank[i] == rank[best] and fronts:
                    front_idx = None
                    for f_idx, front in enumerate(fronts):
                        if best in front:
                            front_idx = f_idx
                            break

                    if front_idx is not None:
                        distances = crowding_distance(fitnesses, fronts[front_idx])
                        best_pos = fronts[front_idx].index(best)
                        i_pos = fronts[front_idx].index(i)
                        if distances[i_pos] > distances[best_pos]:
                            best = i
            selected.append(population[best])

        # 交叉和变异
        new_pop = []
        while len(new_pop) < population_size:
            p1, p2 = random.sample(selected, 2)
            if random.random() < crossover_rate:
                point = random.randint(1, len(p1) - 1)
                c1 = p1[:point] + p2[point:]
                c2 = p2[:point] + p1[point:]
            else:
                c1, c2 = p1[:], p2[:]

            # 变异
            for c in [c1, c2]:
                for i in range(len(c)):
                    if random.random() < mutation_rate:
                        if i % 2 == 0:
                            c[i] = random.uniform(0, C0)
                        else:
                            c[i] = random.uniform(0, C_r)
            new_pop.append(c1)
            if len(new_pop) < population_size:
                new_pop.append(c2)

        population = new_pop

        # 记录进度
        if gen % 50 == 0:
            fitnesses = [evaluate_normalized(ind) for ind in population]
            _, fronts_tmp = non_dominated_sort(population, fitnesses)
            if fronts_tmp:
                print("Generation {0}: Pareto size = {1}".format(gen, len(fronts_tmp[0])))

    # 获取最终的帕累托前沿（使用实际值）
    pareto_front = []
    pareto_results = []

    # 先找到帕累托前沿的索引
    fitnesses = [evaluate_normalized(ind) for ind in population]
    _, final_fronts = non_dominated_sort(population, fitnesses)

    if final_fronts and final_fronts[0]:
        for idx in final_fronts[0]:
            individual = population[idx]
            actual_result = evaluate_actual(individual)
            pareto_front.append(individual)
            pareto_results.append(actual_result)

    return pareto_front, pareto_results


# ==================== 绘制详细运输计划 ====================
def plot_detailed_transport_plan(solution_idx, individual, result):
    """绘制特定解的详细运输计划"""

    yearly_data = result['yearly_data']
    if not yearly_data:
        print("No yearly data available for solution {0}".format(solution_idx))
        return

    # 提取数据
    years = [data['year'] for data in yearly_data]
    elevator_mass = [data['elevator_mass'] for data in yearly_data]
    rocket_mass = [data['rocket_mass'] for data in yearly_data]
    elevator_cost = [data['elevator_cost'] / 1e12 for data in yearly_data]  # 转换为万亿美元
    rocket_cost = [data['rocket_cost'] / 1e12 for data in yearly_data]  # 转换为万亿美元
    unit_cost_elevator = [data['unit_cost_elevator'] for data in yearly_data]
    unit_cost_rocket = [data['unit_cost_rocket'] for data in yearly_data]

    # 计算累计运输量
    cumulative_mass = []
    total = 0
    for data in yearly_data:
        total += data['total_mass']
        cumulative_mass.append(total)

    # 创建4个子图
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # 1. 年运输量
    ax1 = axes[0, 0]
    ax1.plot(years, elevator_mass, 'b-', linewidth=2, label='Space Elevator')
    ax1.plot(years, rocket_mass, 'r--', linewidth=2, label='Rocket System')
    ax1.fill_between(years, 0, elevator_mass, alpha=0.3, color='blue')
    ax1.fill_between(years, 0, rocket_mass, alpha=0.3, color='red')

    ax1.set_xlabel('Year', fontsize=12)
    ax1.set_ylabel('Annual Transport Mass (tons)', fontsize=12)
    ax1.set_title('(a) Annual Transport Mass', fontsize=13, fontweight='bold')
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # 2. 年运输成本
    ax2 = axes[0, 1]
    ax2.plot(years, elevator_cost, 'b-', linewidth=2, label='Space Elevator Cost')
    ax2.plot(years, rocket_cost, 'r--', linewidth=2, label='Rocket System Cost')

    ax2.set_xlabel('Year', fontsize=12)
    ax2.set_ylabel('Annual Cost (Trillion $)', fontsize=12)
    ax2.set_title('(b) Annual Transport Cost', fontsize=13, fontweight='bold')
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    # 3. 累计运输量
    ax3 = axes[1, 0]
    ax3.plot(years, cumulative_mass, 'g-', linewidth=3, label='Cumulative Mass')
    ax3.axhline(y=M_total, color='k', linestyle='--', linewidth=2, label='Target (100M tons)')

    # 标记完成点
    completion_idx = next((i for i, val in enumerate(cumulative_mass) if val >= M_total), None)
    if completion_idx is not None:
        completion_year = years[completion_idx]
        ax3.axvline(x=completion_year, color='r', linestyle=':', linewidth=2,
                    label='Completion: {0}'.format(completion_year))

    ax3.set_xlabel('Year', fontsize=12)
    ax3.set_ylabel('Cumulative Mass (tons)', fontsize=12)
    ax3.set_title('(c) Cumulative Transport Progress', fontsize=13, fontweight='bold')
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3)

    # 4. 单位成本变化
    ax4 = axes[1, 1]
    ax4.plot(years, unit_cost_elevator, 'b-', linewidth=2, label='Space Elevator Unit Cost')
    ax4.plot(years, unit_cost_rocket, 'r--', linewidth=2, label='Rocket System Unit Cost')

    ax4.set_xlabel('Year', fontsize=12)
    ax4.set_ylabel('Unit Cost ($/ton)', fontsize=12)
    ax4.set_title('(d) Unit Cost Over Time', fontsize=13, fontweight='bold')
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)

    plt.suptitle('Detailed Transport Plan for Solution {0}'.format(solution_idx),
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # 打印统计信息
    print("\n" + "=" * 70)
    print("SOLUTION {0} - DETAILED STATISTICS".format(solution_idx))
    print("=" * 70)
    print("Total Cost: ${0:,.2f} Trillion".format(result['total_cost'] / 1e12))
    print("Completion Time: {0} years".format(result['finish_time']))
    print("Completion Year: {0}".format(2050 + result['finish_time'] - 1))
    print("Uniformity: {0:.4f}".format(result['uniformity']))
    print("Total Transported: {0:,.0f} tons".format(result['total_transported']))

    if completion_idx is not None:
        avg_annual_mass = M_total / (completion_idx + 1)
        print("Average Annual Transport: {0:,.0f} tons/year".format(avg_annual_mass))

        # 计算各系统贡献比例
        total_elevator_mass = sum(elevator_mass[:completion_idx + 1])
        total_rocket_mass = sum(rocket_mass[:completion_idx + 1])
        print("Space Elevator Contribution: {0:.1f}%".format(total_elevator_mass / M_total * 100))
        print("Rocket System Contribution: {0:.1f}%".format(total_rocket_mass / M_total * 100))

    # 计算并显示环境影响
    avg_annual_rocket_mass_kg = result['avg_annual_rocket_mass_kg']
    lca_result = annual_env_for_lunar_transport(
        avg_annual_rocket_mass_kg,
        150000,
        prop="RP1_LOX"
    )
    print("Environmental Impact: {0:,.2f} Billion units".format(lca_result['E_t'] / 1e9))
    print("Total Rocket Mass: {0:,.0f} tons".format(result['total_rocket_mass_kg'] / 1000))


# ==================== 绘制帕累托前沿（实际值） ====================
def plot_actual_pareto_front(pareto_front, pareto_results):
    """绘制实际值的帕累托前沿"""
    if not pareto_results:
        print("No Pareto solutions found!")
        return

    # 提取实际值
    total_costs = [r['total_cost'] / 1e12 for r in pareto_results]  # 转换为万亿美元
    finish_times = [r['finish_time'] for r in pareto_results]  # 年

    # 计算每个解的环境影响
    env_impacts = []
    for result in pareto_results:
        avg_annual_rocket_mass_kg = result['avg_annual_rocket_mass_kg']
        lca_result = annual_env_for_lunar_transport(
            avg_annual_rocket_mass_kg,
            150000,  # 默认150吨/次
            prop="RP1_LOX"
        )
        env_impacts.append(lca_result['E_t'] / 1e9)  # 转换为十亿单位以便显示

    # 创建3D图
    fig = plt.figure(figsize=(14, 10))

    # 1. 3D帕累托前沿（成本-时间-环境）
    ax1 = fig.add_subplot(221, projection='3d')
    scatter1 = ax1.scatter(total_costs, finish_times, env_impacts,
                           c=env_impacts, cmap='viridis',
                           s=30, alpha=0.7, edgecolors='k', linewidth=0.5)

    ax1.set_xlabel('Total Cost (Trillion $)', fontsize=11, labelpad=10)
    ax1.set_ylabel('Completion Time (Years)', fontsize=11, labelpad=10)
    ax1.set_zlabel('Environmental Impact (Billion units)', fontsize=11, labelpad=10)
    ax1.set_title('(a) 3D Pareto Front (Cost-Time-Environment)', fontsize=12, fontweight='bold', pad=15)
    ax1.view_init(elev=25, azim=45)

    # 标记极端点
    min_cost_idx = np.argmin(total_costs)
    min_time_idx = np.argmin(finish_times)
    min_env_idx = np.argmin(env_impacts)

    ax1.scatter(total_costs[min_cost_idx], finish_times[min_cost_idx], env_impacts[min_cost_idx],
                s=100, marker='*', color='red', label='Min Cost')
    ax1.scatter(total_costs[min_time_idx], finish_times[min_time_idx], env_impacts[min_time_idx],
                s=100, marker='^', color='blue', label='Min Time')
    ax1.scatter(total_costs[min_env_idx], finish_times[min_env_idx], env_impacts[min_env_idx],
                s=100, marker='s', color='green', label='Min Env')
    ax1.legend(fontsize=9, loc='upper left')

    # 2. 成本-时间二维图
    ax2 = fig.add_subplot(222)
    scatter2 = ax2.scatter(total_costs, finish_times, c=env_impacts, cmap='viridis',
                           s=30, alpha=0.7, edgecolors='k')

    ax2.set_xlabel('Total Cost (Trillion $)', fontsize=11)
    ax2.set_ylabel('Completion Time (Years)', fontsize=11)
    ax2.set_title('(b) Cost vs Time', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3, linestyle='--')

    # 3. 成本分布直方图
    ax3 = fig.add_subplot(223)
    ax3.hist(total_costs, bins=20, edgecolor='black', alpha=0.7, color='skyblue')
    ax3.set_xlabel('Total Cost (Trillion $)', fontsize=11)
    ax3.set_ylabel('Number of Solutions', fontsize=11)
    ax3.set_title('(c) Cost Distribution', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3, linestyle='--')

    # 4. 环境分布直方图
    ax4 = fig.add_subplot(224)
    ax4.hist(env_impacts, bins=20, edgecolor='black', alpha=0.7, color='lightgreen')
    ax4.set_xlabel('Environmental Impact (Billion units)', fontsize=11)
    ax4.set_ylabel('Number of Solutions', fontsize=11)
    ax4.set_title('(d) Environmental Impact Distribution', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, linestyle='--')

    plt.suptitle('Pareto Front Analysis - Actual Values (3 Objectives)', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # 打印统计摘要
    print("\n" + "=" * 70)
    print("PARETO FRONT STATISTICS (3 OBJECTIVES)")
    print("=" * 70)
    print(f"Number of Pareto-optimal solutions: {len(pareto_results)}")

    print("\nCost Statistics:")
    print(f"  Minimum: ${min(total_costs):,.2f} Trillion")
    print(f"  Maximum: ${max(total_costs):,.2f} Trillion")
    print(f"  Average: ${np.mean(total_costs):,.2f} Trillion")
    print(f"  Median: ${np.median(total_costs):,.2f} Trillion")

    print("\nTime Statistics:")
    print(f"  Minimum: {min(finish_times):.0f} years")
    print(f"  Maximum: {max(finish_times):.0f} years")
    print(f"  Average: {np.mean(finish_times):.0f} years")
    print(f"  Median: {np.median(finish_times):.0f} years")

    print("\nEnvironmental Impact Statistics:")
    print(f"  Minimum: {min(env_impacts):,.2f} Billion units")
    print(f"  Maximum: {max(env_impacts):,.2f} Billion units")
    print(f"  Average: {np.mean(env_impacts):,.2f} Billion units")
    print(f"  Median: {np.median(env_impacts):,.2f} Billion units")

    return min_cost_idx, min_time_idx, min_env_idx


# ==================== 主程序 ====================
if __name__ == "__main__":
    print("Running Multi-Objective Genetic Algorithm (NSGA-II)...\n")
    print("=" * 70)

    # 运行NSGA-II算法
    pareto_front, pareto_results = nsga2()

    print("\n" + "=" * 70)
    print("ALGORITHM COMPLETED")
    print("=" * 70)
    print("Found {} Pareto-optimal solutions".format(len(pareto_results)))

    # 绘制实际值的帕累托前沿
    print("\nGenerating Pareto front visualizations...")
    min_cost_idx, min_time_idx, min_env_idx = plot_actual_pareto_front(pareto_front, pareto_results)

    # 保存所有结果
    print("\nSaving all results...")
    all_results = {
        "parameters": {
            "M_total": M_total,
            "C0": C0,
            "C_r": C_r,
            "c_e0": c_e0,
            "c_r0": c_r0,
            "c_e_min": c_e_min,
            "c_r_min": c_r_min,
            "alpha_e": alpha_e,
            "alpha_r": alpha_r,
            "population_size": population_size,
            "generations": generations
        },
        "pareto_solutions": []
    }

    for i, (ind, result) in enumerate(zip(pareto_front, pareto_results)):
        # 计算环境影响
        avg_annual_rocket_mass_kg = result['avg_annual_rocket_mass_kg']
        lca_result = annual_env_for_lunar_transport(
            avg_annual_rocket_mass_kg,
            150000,
            prop="RP1_LOX"
        )

        solution_data = {
            "index": i,
            "fitness": {
                "total_cost": float(result['total_cost']),
                "finish_time": int(result['finish_time']),
                "environmental_impact": float(lca_result['E_t']),
                "uniformity": float(result['uniformity'])
            },
            "rocket_transport": {
                "total_mass_kg": float(result['total_rocket_mass_kg']),
                "avg_annual_mass_kg": float(result['avg_annual_rocket_mass_kg'])
            },
            "individual": [float(x) for x in ind],
            "yearly_data": []
        }

        # 保存每年的详细数据（最多500年）
        max_years_to_save = min(500, len(result['yearly_data']))
        for j in range(max_years_to_save):
            data = result['yearly_data'][j]
            solution_data["yearly_data"].append({
                "year": int(data['year']),
                "elevator_mass": float(data['elevator_mass']),
                "rocket_mass": float(data['rocket_mass']),
                "total_mass": float(data['total_mass']),
                "elevator_cost": float(data['elevator_cost']),
                "rocket_cost": float(data['rocket_cost']),
                "total_cost": float(data['total_cost']),
                "unit_cost_elevator": float(data['unit_cost_elevator']),
                "unit_cost_rocket": float(data['unit_cost_rocket'])
            })

        all_results["pareto_solutions"].append(solution_data)

    # 保存到JSON文件
    with open("./data/pareto_results_detailed.json", "w", encoding='utf-8') as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)

    print("\nAll results saved to: ./data/pareto_results_detailed.json")

    # 绘制三个关键解的详细运输计划
    print("\n" + "=" * 70)
    print("DETAILED TRANSPORT PLANS FOR KEY SOLUTIONS")
    print("=" * 70)

    # 1. 最低成本解
    print("\n1. MINIMUM COST SOLUTION (Index {0}):".format(min_cost_idx))
    plot_detailed_transport_plan(min_cost_idx, pareto_front[min_cost_idx], pareto_results[min_cost_idx])

    # 2. 最短时间解
    print("\n2. MINIMUM TIME SOLUTION (Index {0}):".format(min_time_idx))
    plot_detailed_transport_plan(min_time_idx, pareto_front[min_time_idx], pareto_results[min_time_idx])

    # 3. 最低环境影响解
    print("\n3. MINIMUM ENVIRONMENTAL IMPACT SOLUTION (Index {0}):".format(min_env_idx))
    plot_detailed_transport_plan(min_env_idx, pareto_front[min_env_idx], pareto_results[min_env_idx])

    # 计算并推荐折中解
    print("\n" + "=" * 70)
    print("RECOMMENDED COMPROMISE SOLUTION")
    print("=" * 70)

    # 使用TOPSIS方法找到折中解（三个目标）
    total_costs = [r['total_cost'] for r in pareto_results]
    finish_times = [r['finish_time'] for r in pareto_results]

    # 计算环境影响
    env_impacts = []
    for result in pareto_results:
        avg_annual_rocket_mass_kg = result['avg_annual_rocket_mass_kg']
        lca_result = annual_env_for_lunar_transport(
            avg_annual_rocket_mass_kg,
            150000,
            prop="RP1_LOX"
        )
        env_impacts.append(lca_result['E_t'])

    # 标准化（所有目标都转为越小越好）
    costs_norm = (np.array(total_costs) - min(total_costs)) / (max(total_costs) - min(total_costs) + 1e-10)
    times_norm = (np.array(finish_times) - min(finish_times)) / (max(finish_times) - min(finish_times) + 1e-10)
    env_norm = (np.array(env_impacts) - min(env_impacts)) / (max(env_impacts) - min(env_impacts) + 1e-10)

    # 计算每个解到理想点(0,0,0)的距离
    distances = np.sqrt(costs_norm ** 2 + times_norm ** 2 + env_norm ** 2)
    compromise_idx = np.argmin(distances)

    print(f"\nRecommended compromise solution (Index {compromise_idx}):")
    compromise_result = pareto_results[compromise_idx]
    print(f"  Total Cost: ${compromise_result['total_cost'] / 1e12:,.2f} Trillion")
    print(f"  Completion Time: {compromise_result['finish_time']} years")
    print(f"  Uniformity: {compromise_result['uniformity']:.4f}")

    # 计算并显示环境影响
    avg_annual_rocket_mass_kg = compromise_result['avg_annual_rocket_mass_kg']
    lca_result = annual_env_for_lunar_transport(
        avg_annual_rocket_mass_kg,
        150000,
        prop="RP1_LOX"
    )
    print(f"  Environmental Impact: {lca_result['E_t'] / 1e9:,.2f} Billion units")

    # 绘制折中解的运输计划
    plot_detailed_transport_plan(compromise_idx, pareto_front[compromise_idx], compromise_result)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE")
    print("=" * 70)
    print("\nSummary:")
    print("- Found {0} Pareto-optimal solutions".format(len(pareto_results)))
    print("- Cost range: ${0:,.2f}T - ${1:,.2f}T".format(
        min(total_costs) / 1e12, max(total_costs) / 1e12))
    print("- Time range: {0} - {1} years".format(min(finish_times), max(finish_times)))
    print("- Environmental impact range: {0:,.2f} - {1:,.2f} Billion units".format(
        min(env_impacts) / 1e9, max(env_impacts) / 1e9))
    print("- Uniformity range: {0:.4f} - {1:.4f}".format(
        min([r['uniformity'] for r in pareto_results]),
        max([r['uniformity'] for r in pareto_results])))
    print(f"\nRecommendation: Use solution {compromise_idx} as a balanced compromise.")