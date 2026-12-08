import matplotlib.pyplot as plt
import numpy as np
import random
import json
import math
from mpl_toolkits.mplot3d import Axes3D
import os
from datetime import datetime

# 设置中文字体和字体大小
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# ==================== LCA环境评估模块（统一模型） ====================
g0 = 9.80665  # m/s^2
DELTA_V_SURFACE_TO_TLI = 11200.0  # m/s, engineering approx

# 火箭推进系统参数
ISP_ROCKET = {
    "RP1_LOX": 350.0,
    "LH2_LOX": 450.0,
    "Solid_AP": 260.0
}

# 太空电梯推进系统参数（假设使用高效电力推进）
# 比冲远高于化学火箭（单位：秒）
ISP_ELEVATOR = {
    "Electric_Propulsion": 2000.0,  # 电力推进，比冲很高
    "Solar_Electric": 3000.0,
    "Nuclear_Electric": 5000.0
}

# 火箭排放因子（kg污染物/kg燃料）
EMISSION_FAC_ROCKET = {
    "RP1_LOX": {"CO2": 3.15, "H2O": 1.5, "NOx": 0.02, "CH4": 1e-4, "BC": 1e-4, "HCl": 0.0},
    "LH2_LOX": {"CO2": 0.0, "H2O": 0.125, "NOx": 0.01, "CH4": 0.0, "BC": 0.0, "HCl": 0.0},
    "Solid_AP": {"CO2": 0.7, "H2O": 0.5, "NOx": 0.05, "CH4": 0.0, "BC": 0.01, "HCl": 0.4}
}

# 太空电梯排放因子（使用清洁能源，排放因子很小）
# 假设使用"特殊燃料"（如清洁合成燃料或电力+少量推进剂）
EMISSION_FAC_ELEVATOR = {
    "Clean_Fuel": {
        "CO2": 0.0315,  # 火箭的1%
        "H2O": 0.015,  # 火箭的1%
        "NOx": 0.0002,  # 火箭的1%
        "CH4": 1e-6,  # 火箭的1%
        "BC": 1e-6,  # 火箭的1%
        "HCl": 0.0
    }
}

# 通用环境因子
ALT_MULT = {"CO2": 1.0, "H2O": 2.0, "NOx": 2.0, "BC": 10.0, "HCl": 1.0, "CH4": 1.0}
CF_GWP = {"CO2": 1.0, "CH4": 28.0, "N2O": 265.0, "NOx": 3.0, "H2O": 0.5, "BC": 1000.0, "HCl": 0.0}
CF_ODP = {"HCl": 0.02, "CO2": 0.0, "CH4": 0.0, "NOx": 0.0, "H2O": 0.0, "BC": 0.0}
CF_ADP_MAT = {"Al": 0.01, "Ti": 0.03, "CFRP": 0.05, "RE": 0.7, "NbTa": 0.5}

# 火箭材料份额
MAT_SHARE_ROCKET = {"Al": 0.60, "Ti": 0.10, "CFRP": 0.20, "RE": 0.03, "NbTa": 0.07}

# 太空电梯材料份额（更环保、可回收材料）
MAT_SHARE_ELEVATOR = {"Al": 0.70, "Ti": 0.05, "CFRP": 0.20, "RE": 0.02, "NbTa": 0.03}

# 结构系数
STRUCT_FACTOR_ROCKET = 2.0
STRUCT_FACTOR_ELEVATOR = 0.1  # 太空电梯结构效率更高

# 可重复使用次数
REUSE_N_ROCKET = 1.0
REUSE_N_ELEVATOR = 100.0  # 太空电梯可重复使用次数远高于火箭

# Δv需求（太空电梯可能需要的Δv较小）
DELTA_V_ROCKET = DELTA_V_SURFACE_TO_TLI
DELTA_V_ELEVATOR = 5000.0  # 假设太空电梯需要的Δv较小（如从地表到地球静止轨道）

# 权重（默认值；视为场景参数）
w_gwp_default, w_odp_default, w_adp_default = 0.7, 0.2, 0.1

# ==================== 新增：时间衰减函数 ====================
T_MAX = 10000  # 最大时间范围
LAMBDA_CO2 = -np.log(0.5) / T_MAX  # 衰减系数，T_MAX年后衰减到50%
LAMBDA_H2O = -np.log(0.5) / T_MAX
LAMBDA_NOX = -np.log(0.5) / T_MAX


def get_emission_decay_factor(t, lambda_coeff):
    """计算排放因子的衰减因子"""
    # 指数衰减，从1衰减到0.5
    decay_factor = 0.5 + 0.5 * np.exp(-lambda_coeff * t)
    return decay_factor


def get_time_variant_emission_factors(emission_factors, t):
    """获取随时间衰减的排放因子"""
    decay_co2 = get_emission_decay_factor(t, LAMBDA_CO2)
    decay_h2o = get_emission_decay_factor(t, LAMBDA_H2O)
    decay_nox = get_emission_decay_factor(t, LAMBDA_NOX)

    time_variant_factors = emission_factors.copy()
    if 'CO2' in time_variant_factors:
        time_variant_factors['CO2'] *= decay_co2
    if 'H2O' in time_variant_factors:
        time_variant_factors['H2O'] *= decay_h2o
    if 'NOx' in time_variant_factors:
        time_variant_factors['NOx'] *= decay_nox

    return time_variant_factors


def calculate_environmental_impact(payload_kg, system_type="rocket",
                                   prop_type="RP1_LOX", delta_v=None,
                                   k_struct=None, reuse_n=None,
                                   w_gwp=None, w_odp=None, w_adp=None,
                                   t=0):  # 新增时间参数t
    """统一的环境影响计算函数，适用于火箭和太空电梯，支持时间衰减"""
    if w_gwp is None: w_gwp = w_gwp_default
    if w_odp is None: w_odp = w_odp_default
    if w_adp is None: w_adp = w_adp_default

    if payload_kg <= 0.0:
        return 0.0

    # 根据系统类型选择参数
    if system_type == "rocket":
        isp_dict = ISP_ROCKET
        base_ef_dict = EMISSION_FAC_ROCKET
        mat_share = MAT_SHARE_ROCKET
        if delta_v is None: delta_v = DELTA_V_ROCKET
        if k_struct is None: k_struct = STRUCT_FACTOR_ROCKET
        if reuse_n is None: reuse_n = REUSE_N_ROCKET
    elif system_type == "elevator":
        isp_dict = ISP_ELEVATOR
        base_ef_dict = EMISSION_FAC_ELEVATOR
        mat_share = MAT_SHARE_ELEVATOR
        if delta_v is None: delta_v = DELTA_V_ELEVATOR
        if k_struct is None: k_struct = STRUCT_FACTOR_ELEVATOR
        if reuse_n is None: reuse_n = REUSE_N_ELEVATOR
    else:
        raise ValueError(f"Unknown system type: {system_type}")

    # 获取推进剂参数
    isp = isp_dict.get(prop_type, isp_dict[list(isp_dict.keys())[0]])

    # 获取随时间衰减的排放因子
    base_ef = base_ef_dict.get(prop_type, base_ef_dict[list(base_ef_dict.keys())[0]])
    ef = get_time_variant_emission_factors(base_ef, t)

    # 计算燃料和结构材料（使用相同的物理公式）
    R = math.exp(delta_v / (isp * g0))
    m_struct = k_struct * payload_kg
    m_fuel = (R - 1.0) * (payload_kg + m_struct)
    m_struct_eq = m_struct / max(1.0, reuse_n)

    # 计算排放物
    emis = {}
    for pol, fac in ef.items():
        emis[pol] = fac * m_fuel

    # 计算GWP（全球变暖潜势）
    GWP_total = 0.0
    for pol, mass in emis.items():
        cf = CF_GWP.get(pol, 0.0) * ALT_MULT.get(pol, 1.0)
        GWP_total += mass * cf

    # 计算ODP（臭氧消耗潜势）
    ODP_total = 0.0
    for pol, mass in emis.items():
        ODP_total += mass * CF_ODP.get(pol, 0.0)

    # 计算ADP（资源消耗）
    ADP_total = 0.0
    for mat, share in mat_share.items():
        m_mat = m_struct_eq * share
        ADP_total += m_mat * CF_ADP_MAT.get(mat, 0.0)

    # 计算加权综合环境指标
    E_total = w_gwp * GWP_total + w_odp * ODP_total + w_adp * ADP_total

    return E_total


def calculate_combined_impact(rocket_payload_kg, elevator_payload_kg,
                              rocket_prop="RP1_LOX", elevator_prop="Clean_Fuel",
                              w_gwp=None, w_odp=None, w_adp=None, t=0):
    """计算火箭和太空电梯的联合环境影响，考虑时间衰减"""
    rocket_impact = calculate_environmental_impact(
        rocket_payload_kg,
        system_type="rocket",
        prop_type=rocket_prop,
        delta_v=DELTA_V_ROCKET,
        k_struct=STRUCT_FACTOR_ROCKET,
        reuse_n=REUSE_N_ROCKET,
        w_gwp=w_gwp,
        w_odp=w_odp,
        w_adp=w_adp,
        t=t
    )

    elevator_impact = calculate_environmental_impact(
        elevator_payload_kg,
        system_type="elevator",
        prop_type=elevator_prop,
        delta_v=DELTA_V_ELEVATOR,
        k_struct=STRUCT_FACTOR_ELEVATOR,
        reuse_n=REUSE_N_ELEVATOR,
        w_gwp=w_gwp,
        w_odp=w_odp,
        w_adp=w_adp,
        t=t
    )

    return rocket_impact + elevator_impact


# ==================== 三种情景参数 ====================
SCENARIO_PARAMS = {
    "rocket_dominated": 0.15,  # 火箭主导型 (0~0.3)
    "mixed": 0.5,  # 混合型 (0.3~0.7)
    "elevator_dominated": 0.85  # 电梯主导型 (0.7~1)
}


def get_scenario_description(scenario_param):
    """根据参数获取情景描述"""
    if scenario_param <= 0.3:
        return "高强度火箭主导型扩张"
    elif scenario_param <= 0.7:
        return "电梯-火箭联合使用型扩张"
    else:
        return "电梯主导型低排放扩张"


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

SEGMENT = 20
N_SEG = T_MAX // SEGMENT
T_max = 1000

# 遗传算法参数
population_size = 500
generations = 500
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
    return x_e[:T_MAX], x_r[:T_MAX]


# ==================== 评估函数（返回实际值，非归一化） ====================
def evaluate_actual(ind):
    """评估函数，返回实际值（非归一化），考虑时间衰减"""
    x_e_seq, x_r_seq = decode(ind)

    total_transported = 0
    total_cost = 0  # 美元
    yearly_masses = []
    finish_time = T_MAX

    # 计算每年的运输和成本
    yearly_data = []

    # 新增：记录每年的火箭和电梯运输量
    yearly_rocket_mass = []
    yearly_elevator_mass = []

    # ==================== 修改：逐年计算环境指标（考虑时间衰减） ====================
    yearly_env_impacts = []
    yearly_rocket_env = []
    yearly_elevator_env = []

    for t in range(T_MAX):
        x_e = x_e_seq[t]
        x_r = x_r_seq[t]

        yearly_mass = x_e + x_r
        yearly_masses.append(yearly_mass)
        total_transported += yearly_mass

        # 记录每年的运输量
        yearly_rocket_mass.append(x_r)
        yearly_elevator_mass.append(x_e)

        # 计算单位成本
        c_e = unit_cost(t, c_e0, c_e_min, alpha_e)  # 美元/吨
        c_r = unit_cost(t, c_r0, c_r_min, alpha_r)  # 美元/吨

        # 计算年成本
        year_cost_e = c_e * x_e  # 空间电梯年成本，美元
        year_cost_r = c_r * x_r  # 火箭年成本，美元
        year_total_cost = year_cost_e + year_cost_r

        total_cost += year_total_cost

        # 转换为kg
        rocket_payload_kg = x_r * 1000
        elevator_payload_kg = x_e * 1000

        # 计算当年的环境指标（传入时间t）
        year_rocket_env = calculate_environmental_impact(
            rocket_payload_kg,
            system_type="rocket",
            prop_type="RP1_LOX",
            t=t  # 传入时间
        )

        year_elevator_env = calculate_environmental_impact(
            elevator_payload_kg,
            system_type="elevator",
            prop_type="Clean_Fuel",
            t=t  # 传入时间
        )

        year_total_env = year_rocket_env + year_elevator_env

        yearly_env_impacts.append(year_total_env)
        yearly_rocket_env.append(year_rocket_env)
        yearly_elevator_env.append(year_elevator_env)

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
            'unit_cost_rocket': c_r,
            'environmental_impact': year_total_env,
            'rocket_env_impact': year_rocket_env,
            'elevator_env_impact': year_elevator_env
        })

        # 检查是否完成
        if total_transported >= M_total and finish_time == T_MAX:
            finish_time = t + 1  # 第t年完成（从0开始计数）
            break

    # 如果未完成，给予惩罚
    if total_transported < M_total:
        missing_ratio = (M_total - total_transported) / M_total
        total_cost *= (1 + missing_ratio * 5)  # 惩罚系数
        finish_time = T_MAX

    # 计算运输分布均匀性（仅用于分析，不作为优化目标）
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

    # 计算平均环境指标
    avg_annual_env_impact = np.mean(yearly_env_impacts[:finish_time]) if finish_time > 0 else 0

    return {
        'total_cost': total_cost,  # 美元
        'finish_time': finish_time,  # 年
        'uniformity': uniformity,  # 无量纲（仅分析用）
        'yearly_data': yearly_data,  # 每年的详细数据
        'total_transported': total_transported,  # 总运输量
        'avg_annual_env_impact': avg_annual_env_impact,  # 年平均综合环境指标
        'yearly_env_impacts': yearly_env_impacts,  # 新增：每年的环境指标
        'yearly_rocket_env': yearly_rocket_env,  # 新增：每年的火箭环境指标
        'yearly_elevator_env': yearly_elevator_env  # 新增：每年的电梯环境指标
    }


# ==================== 评估函数（用于遗传算法，归一化） ====================
def evaluate_normalized(ind, scenario_param=0.5):
    """用于遗传算法的评估函数，返回归一化值（三个目标），考虑情景参数"""
    result = evaluate_actual(ind)

    # 提取三个目标值
    cost = result['total_cost']
    time = result['finish_time']
    env_impact = result['avg_annual_env_impact']

    # 计算情景一致性惩罚
    x_e_seq, x_r_seq = decode(ind)
    total_mass = sum(x_e_seq[:result['finish_time']]) + sum(x_r_seq[:result['finish_time']])
    if total_mass > 0:
        elevator_ratio = sum(x_e_seq[:result['finish_time']]) / total_mass

        # 计算实际比例与情景期望的偏差
        if scenario_param <= 0.3:  # 火箭主导
            target_ratio = 0.2  # 期望电梯比例20%
        elif scenario_param <= 0.7:  # 混合
            target_ratio = 0.5  # 期望电梯比例50%
        else:  # 电梯主导
            target_ratio = 0.8  # 期望电梯比例80%

        ratio_deviation = abs(elevator_ratio - target_ratio)
        # 添加轻微惩罚（可根据需要调整权重）
        scenario_penalty = 1.0 + 0.1 * ratio_deviation
    else:
        scenario_penalty = 1.0

    # 应用惩罚（轻微影响，主要是引导搜索方向）
    cost *= scenario_penalty
    env_impact *= scenario_penalty

    # 归一化
    cost_norm = cost / (M_total * c_r0)  # 成本归一化
    time_norm = time / T_MAX  # 时间归一化
    env_norm = env_impact / (M_total * 1000) if M_total > 0 else 0  # 环境指标归一化

    return cost_norm, time_norm, env_norm


# ==================== 支配关系 ====================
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
def nsga2(scenario_param=0.5):
    """NSGA-II算法，支持情景参数"""
    population = []

    for _ in range(population_size):
        individual = []
        for seg_idx in range(N_SEG):
            # 根据情景参数调整生成策略
            rocket_penalty = scenario_param  # 火箭惩罚系数
            elevator_penalty = 1 - scenario_param  # 电梯惩罚系数

            # 生成电梯运输量，应用情景惩罚
            if random.random() < elevator_penalty:
                # 倾向于选择电梯
                elevator_val = random.uniform(C0 * 0.7, C0)  # 较高值
            else:
                elevator_val = random.uniform(0, C0 * 0.3)  # 较低值
            individual.append(elevator_val)

            # 生成火箭运输量，应用情景惩罚
            if random.random() < rocket_penalty:
                # 倾向于选择火箭
                rocket_val = random.uniform(C_r * 0.7, C_r)  # 较高值
            else:
                rocket_val = random.uniform(0, C_r * 0.3)  # 较低值
            individual.append(rocket_val)

        population.append(individual)

    pareto_history = []

    for gen in range(generations):
        # 评估所有个体（使用归一化值，传入情景参数）
        fitnesses = [evaluate_normalized(ind, scenario_param) for ind in population]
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

            # 变异（考虑情景参数）
            for c in [c1, c2]:
                for i in range(len(c)):
                    if random.random() < mutation_rate:
                        if i % 2 == 0:  # 电梯基因
                            # 根据情景参数调整变异策略
                            if random.random() < (1 - scenario_param):  # 电梯惩罚影响
                                c[i] = random.uniform(C0 * 0.7, C0)  # 向高值变异
                            else:
                                c[i] = random.uniform(0, C0 * 0.3)  # 向低值变异
                        else:  # 火箭基因
                            if random.random() < scenario_param:  # 火箭惩罚影响
                                c[i] = random.uniform(C_r * 0.7, C_r)  # 向高值变异
                            else:
                                c[i] = random.uniform(0, C_r * 0.3)  # 向低值变异
            new_pop.append(c1)
            if len(new_pop) < population_size:
                new_pop.append(c2)

        population = new_pop

        # 记录进度
        if gen % 10 == 0:
            fitnesses = [evaluate_normalized(ind, scenario_param) for ind in population]
            _, fronts_tmp = non_dominated_sort(population, fitnesses)
            if fronts_tmp:
                print("Generation {0}: Pareto size = {1}".format(gen, len(fronts_tmp[0])))

    # 获取最终的帕累托前沿（使用实际值）
    pareto_front = []
    pareto_results = []

    # 先找到帕累托前沿的索引
    fitnesses = [evaluate_normalized(ind, scenario_param) for ind in population]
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
    env_impacts = [data['environmental_impact'] / 1e9 for data in yearly_data]  # 综合环境指标转换为十亿单位
    rocket_env_impacts = [data['rocket_env_impact'] / 1e9 for data in yearly_data]  # 火箭环境指标
    elevator_env_impacts = [data['elevator_env_impact'] / 1e9 for data in yearly_data]  # 太空电梯环境指标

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

    # 4. 年环境指标分解
    ax4 = axes[1, 1]
    ax4.plot(years, env_impacts, 'k-', linewidth=3, label='Total Environmental Impact')
    ax4.plot(years, rocket_env_impacts, 'r--', linewidth=2, label='Rocket Impact')
    ax4.plot(years, elevator_env_impacts, 'b:', linewidth=2, label='Elevator Impact')

    # 计算并标注比例
    if completion_idx is not None:
        total_rocket_env = sum(rocket_env_impacts[:completion_idx + 1])
        total_elevator_env = sum(elevator_env_impacts[:completion_idx + 1])
        rocket_ratio = total_rocket_env / (total_rocket_env + total_elevator_env) * 100 if (
                                                                                                   total_rocket_env + total_elevator_env) > 0 else 0
        elevator_ratio = 100 - rocket_ratio

        ax4.text(0.05, 0.95, f'Rocket: {rocket_ratio:.1f}%', transform=ax4.transAxes,
                 fontsize=10, verticalalignment='top', color='red')
        ax4.text(0.05, 0.88, f'Elevator: {elevator_ratio:.1f}%', transform=ax4.transAxes,
                 fontsize=10, verticalalignment='top', color='blue')

    ax4.set_xlabel('Year', fontsize=12)
    ax4.set_ylabel('Environmental Impact (Billion units)', fontsize=12)
    ax4.set_title('(d) Annual Environmental Impact (Decomposed)', fontsize=13, fontweight='bold')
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
    print("Average Annual Environmental Impact: {0:,.2f} units".format(result['avg_annual_env_impact']))

    if completion_idx is not None:
        avg_annual_mass = M_total / (completion_idx + 1)
        print("Average Annual Transport: {0:,.0f} tons/year".format(avg_annual_mass))

        # 计算各系统贡献比例
        total_elevator_mass = sum(elevator_mass[:completion_idx + 1])
        total_rocket_mass = sum(rocket_mass[:completion_idx + 1])
        print("Space Elevator Mass Contribution: {0:.1f}%".format(total_elevator_mass / M_total * 100))
        print("Rocket System Mass Contribution: {0:.1f}%".format(total_rocket_mass / M_total * 100))

        # 计算环境指标贡献比例
        total_env_impact = sum(env_impacts[:completion_idx + 1]) * 1e9  # 转换回原始单位
        total_rocket_env = sum(rocket_env_impacts[:completion_idx + 1]) * 1e9
        total_elevator_env = sum(elevator_env_impacts[:completion_idx + 1]) * 1e9

        print("Total Environmental Impact: {0:,.2f} units".format(total_env_impact))
        print("Rocket Environmental Contribution: {0:.1f}%".format(
            total_rocket_env / total_env_impact * 100 if total_env_impact > 0 else 0))
        print("Elevator Environmental Contribution: {0:.1f}%".format(
            total_elevator_env / total_env_impact * 100 if total_env_impact > 0 else 0))

        # 计算单位质量环境影响
        rocket_unit_impact = total_rocket_env / total_rocket_mass if total_rocket_mass > 0 else 0
        elevator_unit_impact = total_elevator_env / total_elevator_mass if total_elevator_mass > 0 else 0
        print("Rocket Unit Environmental Impact: {0:,.2f} units/ton".format(rocket_unit_impact))
        print("Elevator Unit Environmental Impact: {0:,.2f} units/ton".format(elevator_unit_impact))
        print("Elevator/Rocket Impact Ratio: {0:.2%}".format(
            elevator_unit_impact / rocket_unit_impact if rocket_unit_impact > 0 else 0))


# ==================== 绘制帕累托前沿（实际值） ====================
def plot_actual_pareto_front(pareto_results, scenario_name="Default"):
    """绘制实际值的帕累托前沿"""
    if not pareto_results:
        print("No Pareto solutions found!")
        return

    # 提取实际值
    total_costs = [r['total_cost'] / 1e12 for r in pareto_results]  # 转换为万亿美元
    finish_times = [r['finish_time'] for r in pareto_results]  # 年
    env_impacts = [r['avg_annual_env_impact'] for r in pareto_results]  # 年平均综合环境指标

    # 创建3D图
    fig = plt.figure(figsize=(14, 10))

    # 1. 3D帕累托前沿
    ax1 = fig.add_subplot(221, projection='3d')
    scatter1 = ax1.scatter(total_costs, finish_times, env_impacts,
                           c=env_impacts, cmap='viridis',
                           s=30, alpha=0.7, edgecolors='k', linewidth=0.5)

    ax1.set_xlabel('Total Cost (Trillion $)', fontsize=11, labelpad=10)
    ax1.set_ylabel('Completion Time (Years)', fontsize=11, labelpad=10)
    ax1.set_zlabel('Avg Annual Env Impact', fontsize=11, labelpad=10)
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
                s=100, marker='s', color='green', label='Min Env Impact')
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
    ax4.set_xlabel('Average Annual Environmental Impact', fontsize=11)
    ax4.set_ylabel('Number of Solutions', fontsize=11)
    ax4.set_title('(d) Environmental Impact Distribution', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3, linestyle='--')

    plt.suptitle(f'Pareto Front Analysis - {scenario_name}', fontsize=16, fontweight='bold',
                 y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # 打印统计摘要
    print("\n" + "=" * 70)
    print(f"PARETO FRONT STATISTICS - {scenario_name.upper()}")
    print("=" * 70)
    print("Number of Pareto-optimal solutions: {0}".format(len(pareto_results)))
    print("\nCost Statistics:")
    print("  Minimum: ${0:,.2f} Trillion".format(min(total_costs)))
    print("  Maximum: ${0:,.2f} Trillion".format(max(total_costs)))
    print("  Average: ${0:,.2f} Trillion".format(np.mean(total_costs)))
    print("  Median: ${0:,.2f} Trillion".format(np.median(total_costs)))

    print("\nTime Statistics:")
    print("  Minimum: {0:.0f} years".format(min(finish_times)))
    print("  Maximum: {0:.0f} years".format(max(finish_times)))
    print("  Average: {0:.0f} years".format(np.mean(finish_times)))
    print("  Median: {0:.0f} years".format(np.median(finish_times)))

    print("\nEnvironmental Impact Statistics:")
    print("  Minimum: {0:,.2f}".format(min(env_impacts)))
    print("  Maximum: {0:,.2f}".format(max(env_impacts)))
    print("  Average: {0:,.2f}".format(np.mean(env_impacts)))
    print("  Median: {0:,.2f}".format(np.median(env_impacts)))

    return min_cost_idx, min_time_idx, min_env_idx


# ==================== 绘制情景分析 ====================
def plot_scenario_analysis(scenario_name, scenario_param, pareto_results):
    """绘制单个情景的详细分析"""
    if not pareto_results:
        return

    # 提取数据
    total_costs = [r['total_cost'] / 1e12 for r in pareto_results]
    finish_times = [r['finish_time'] for r in pareto_results]
    env_impacts = [r['avg_annual_env_impact'] for r in pareto_results]

    # 计算电梯平均比例
    elevator_ratios = []
    for result in pareto_results:
        yearly_data = result['yearly_data']
        if not yearly_data:
            elevator_ratios.append(0)
            continue

        total_elevator = sum([d['elevator_mass'] for d in yearly_data])
        total_rocket = sum([d['rocket_mass'] for d in yearly_data])
        total_mass = total_elevator + total_rocket
        elevator_ratio = total_elevator / total_mass if total_mass > 0 else 0
        elevator_ratios.append(elevator_ratio * 100)  # 转换为百分比

    # 创建分析图
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    # 1. 成本-时间图
    ax1 = axes[0, 0]
    sc1 = ax1.scatter(total_costs, finish_times, c=elevator_ratios,
                      cmap='RdYlBu', s=50, alpha=0.7, edgecolors='k')
    ax1.set_xlabel('Total Cost (Trillion $)', fontsize=11)
    ax1.set_ylabel('Completion Time (Years)', fontsize=11)
    ax1.set_title(f'(a) Cost-Time Distribution\nElevator Ratio: {np.mean(elevator_ratios):.1f}%')
    ax1.grid(True, alpha=0.3)

    # 2. 电梯比例分布
    ax2 = axes[0, 1]
    ax2.hist(elevator_ratios, bins=20, edgecolor='black', alpha=0.7,
             color='lightblue')
    ax2.axvline(x=np.mean(elevator_ratios), color='r', linestyle='--',
                label=f'Mean: {np.mean(elevator_ratios):.1f}%')
    ax2.set_xlabel('Elevator Transport Ratio (%)')
    ax2.set_ylabel('Number of Solutions')
    ax2.set_title('(b) Elevator Transport Ratio Distribution')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # 3. 环境影响分布
    ax3 = axes[0, 2]
    ax3.hist(env_impacts, bins=20, edgecolor='black', alpha=0.7,
             color='lightgreen')
    ax3.set_xlabel('Average Annual Environmental Impact')
    ax3.set_ylabel('Number of Solutions')
    ax3.set_title('(c) Environmental Impact Distribution')
    ax3.grid(True, alpha=0.3)

    # 4. 排放因子衰减曲线
    ax4 = axes[1, 0]
    years = np.arange(0, T_max, 100)
    co2_decay = [get_emission_decay_factor(t, LAMBDA_CO2) for t in years]
    h2o_decay = [get_emission_decay_factor(t, LAMBDA_H2O) for t in years]
    nox_decay = [get_emission_decay_factor(t, LAMBDA_NOX) for t in years]

    ax4.plot(years, co2_decay, 'r-', label='CO₂ Emission Factor')
    ax4.plot(years, h2o_decay, 'b-', label='H₂O Emission Factor')
    ax4.plot(years, nox_decay, 'g-', label='NOx Emission Factor')
    ax4.set_xlabel('Year')
    ax4.set_ylabel('Emission Factor (Relative)')
    ax4.set_title('(d) Emission Factor Time Decay')
    ax4.legend()
    ax4.grid(True, alpha=0.3)

    # 5. 情景参数影响
    ax5 = axes[1, 1]
    scenario_params = np.linspace(0, 1, 4)
    elevator_preferences = []
    rocket_preferences = []

    for param in scenario_params:
        elevator_preferences.append(1 - param)  # 电梯偏好 = 1 - 火箭惩罚
        rocket_preferences.append(param)  # 火箭偏好 = 火箭惩罚

    ax5.plot(scenario_params, elevator_preferences, 'b-', linewidth=3,
             label='Elevator Preference')
    ax5.plot(scenario_params, rocket_preferences, 'r-', linewidth=3,
             label='Rocket Preference')
    ax5.axvline(x=scenario_param, color='k', linestyle='--',
                label=f'Current Param: {scenario_param:.2f}')

    # 标记三种情景区域
    ax5.axvspan(0, 0.3, alpha=0.1, color='red', label='Rocket Dominated')
    ax5.axvspan(0.3, 0.7, alpha=0.1, color='purple', label='Mixed')
    ax5.axvspan(0.7, 1.0, alpha=0.1, color='blue', label='Elevator Dominated')

    ax5.set_xlabel('Scenario Parameter')
    ax5.set_ylabel('Preference Intensity')
    ax5.set_title('(e) Scenario Parameter Impact on Preference')
    ax5.legend(loc='upper center', bbox_to_anchor=(0.5, -0.15), ncol=3)
    ax5.grid(True, alpha=0.3)

    # 6. 关键指标统计
    ax6 = axes[1, 2]
    ax6.axis('off')

    stats_text = f"""
Scenario: {get_scenario_description(scenario_param)}
Parameter: {scenario_param:.2f}
Pareto Solutions: {len(pareto_results)}

Average Elevator Ratio: {np.mean(elevator_ratios):.1f}%
Average Completion Time: {np.mean(finish_times):.0f} years
Average Total Cost: {np.mean(total_costs):.2f} Trillion $
Average Env Impact: {np.mean(env_impacts):.2e}

Cost Range: [{min(total_costs):.2f}, {max(total_costs):.2f}] Trillion $
Time Range: [{min(finish_times)}, {max(finish_times)}] years
Env Impact Range: [{min(env_impacts):.2e}, {max(env_impacts):.2e}]
    """

    ax6.text(0.1, 0.95, stats_text, transform=ax6.transAxes,
             fontsize=10, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.suptitle(f'Scenario Analysis: {scenario_name} ({get_scenario_description(scenario_param)})',
                 fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()


# ==================== 绘制情景对比 ====================
def plot_scenario_comparison(all_scenario_results):
    """绘制三种情景对比图"""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))

    scenario_names = list(all_scenario_results.keys())
    colors = ['red', 'purple', 'blue']

    # 准备数据
    all_costs = []
    all_times = []
    all_envs = []
    all_elevator_ratios = []

    for scenario_name in scenario_names:
        results = all_scenario_results[scenario_name]["pareto_results"]

        # 提取每个情景的数据
        scenario_costs = [r['total_cost'] / 1e12 for r in results]
        scenario_times = [r['finish_time'] for r in results]
        scenario_envs = [r['avg_annual_env_impact'] for r in results]

        # 计算电梯比例
        scenario_elevator_ratios = []
        for result in results:
            yearly_data = result['yearly_data']
            if yearly_data:
                total_elevator = sum([d['elevator_mass'] for d in yearly_data])
                total_rocket = sum([d['rocket_mass'] for d in yearly_data])
                total_mass = total_elevator + total_rocket
                ratio = total_elevator / total_mass if total_mass > 0 else 0
                scenario_elevator_ratios.append(ratio * 100)
            else:
                scenario_elevator_ratios.append(0)

        all_costs.append(scenario_costs)
        all_times.append(scenario_times)
        all_envs.append(scenario_envs)
        all_elevator_ratios.append(scenario_elevator_ratios)

    # 1. 成本箱线图对比
    ax1 = axes[0, 0]
    bp1 = ax1.boxplot(all_costs, labels=scenario_names, patch_artist=True)
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax1.set_ylabel('Total Cost (Trillion $)')
    ax1.set_title('(a) Cost Distribution Comparison')
    ax1.grid(True, alpha=0.3, axis='y')

    # 2. 时间箱线图对比
    ax2 = axes[0, 1]
    bp2 = ax2.boxplot(all_times, labels=scenario_names, patch_artist=True)
    for patch, color in zip(bp2['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax2.set_ylabel('Completion Time (Years)')
    ax2.set_title('(b) Completion Time Comparison')
    ax2.grid(True, alpha=0.3, axis='y')

    # 3. 环境指标箱线图对比
    ax3 = axes[0, 2]
    bp3 = ax3.boxplot(all_envs, labels=scenario_names, patch_artist=True)
    for patch, color in zip(bp3['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax3.set_ylabel('Average Annual Environmental Impact')
    ax3.set_title('(c) Environmental Impact Comparison')
    ax3.grid(True, alpha=0.3, axis='y')

    # 4. 电梯比例箱线图对比
    ax4 = axes[1, 0]
    bp4 = ax4.boxplot(all_elevator_ratios, labels=scenario_names, patch_artist=True)
    for patch, color in zip(bp4['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)
    ax4.set_ylabel('Elevator Transport Ratio (%)')
    ax4.set_title('(d) Transport Mode Comparison')
    ax4.grid(True, alpha=0.3, axis='y')

    # 5. 帕累托前沿对比（成本-环境）
    ax5 = axes[1, 1]
    for idx, scenario_name in enumerate(scenario_names):
        results = all_scenario_results[scenario_name]["pareto_results"]
        costs = [r['total_cost'] / 1e12 for r in results]
        envs = [r['avg_annual_env_impact'] for r in results]
        ax5.scatter(costs, envs, color=colors[idx], alpha=0.6,
                    s=30, label=scenario_name, edgecolors='k', linewidth=0.5)

    ax5.set_xlabel('Total Cost (Trillion $)')
    ax5.set_ylabel('Average Annual Environmental Impact')
    ax5.set_title('(e) Cost-Environment Pareto Front Comparison')
    ax5.legend()
    ax5.grid(True, alpha=0.3)

    # 6. 综合性能雷达图
    ax6 = axes[1, 2]

    # 计算每个情景的平均性能指标（归一化）
    radar_categories = ['Cost', 'Time', 'Environment', 'Elevator Ratio', 'Sustainability']
    n_categories = len(radar_categories)

    # 计算角度
    angles = np.linspace(0, 2 * np.pi, n_categories, endpoint=False).tolist()
    angles += angles[:1]  # 闭合图形

    for idx, scenario_name in enumerate(scenario_names):
        # 归一化指标（越小越好，除了电梯比例和可持续性）
        avg_cost = np.mean(all_costs[idx])
        avg_time = np.mean(all_times[idx])
        avg_env = np.mean(all_envs[idx])
        avg_elevator_ratio = np.mean(all_elevator_ratios[idx]) / 100  # 转换为0-1

        # 可持续性指标：综合考虑环境、电梯比例、时间分布
        sustainability = (1 - avg_env / max([np.mean(e) for e in all_envs])) * 0.4 + \
                         avg_elevator_ratio * 0.4 + \
                         (1 - avg_time / T_MAX) * 0.2

        # 归一化到0-1（注意：成本、时间、环境是越小越好）
        norm_cost = 1 - (avg_cost - min([np.mean(c) for c in all_costs])) / \
                    (max([np.mean(c) for c in all_costs]) - min([np.mean(c) for c in all_costs]) + 1e-10)
        norm_time = 1 - (avg_time - min([np.mean(t) for t in all_times])) / \
                    (max([np.mean(t) for t in all_times]) - min([np.mean(t) for t in all_times]) + 1e-10)
        norm_env = 1 - (avg_env - min([np.mean(e) for e in all_envs])) / \
                   (max([np.mean(e) for e in all_envs]) - min([np.mean(e) for e in all_envs]) + 1e-10)

        values = [norm_cost, norm_time, norm_env, avg_elevator_ratio, sustainability]
        values += values[:1]  # 闭合图形

        ax6.plot(angles, values, color=colors[idx], linewidth=2, label=scenario_name)
        ax6.fill(angles, values, color=colors[idx], alpha=0.25)

    ax6.set_xticks(angles[:-1])
    ax6.set_xticklabels(radar_categories)
    ax6.set_ylim(0, 1)
    ax6.set_title('(f) Comprehensive Performance Radar Chart')
    ax6.legend(loc='upper right', bbox_to_anchor=(1.3, 1))
    ax6.grid(True, alpha=0.3)

    plt.suptitle('Three Scenarios Comparative Analysis', fontsize=16, fontweight='bold', y=0.98)
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show()

    # 打印对比总结
    print("\n" + "=" * 70)
    print("Three Scenarios Comparison Summary")
    print("=" * 70)

    for idx, scenario_name in enumerate(scenario_names):
        description = all_scenario_results[scenario_name]["description"]
        print(f"\n{scenario_name} ({description}):")
        print(f"  Average Elevator Ratio: {np.mean(all_elevator_ratios[idx]):.1f}%")
        print(f"  Average Cost: {np.mean(all_costs[idx]):.2f} Trillion $")
        print(f"  Average Time: {np.mean(all_times[idx]):.0f} years")
        print(f"  Average Environmental Impact: {np.mean(all_envs[idx]):.2e}")


# ==================== 保存情景结果 ====================
def save_scenario_results(all_scenario_results):
    """保存所有情景的结果"""
    os.makedirs("./data/scenarios", exist_ok=True)

    # 创建时间戳
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 准备保存的数据
    save_data = {
        "analysis_time": timestamp,
        "parameters": {
            "M_total": M_total,
            "T_max": T_MAX,
            "emission_decay_lambda": {
                "CO2": LAMBDA_CO2,
                "H2O": LAMBDA_H2O,
                "NOx": LAMBDA_NOX
            },
            "scenarios": SCENARIO_PARAMS
        },
        "scenario_results": {}
    }

    for scenario_name, data in all_scenario_results.items():
        scenario_param = data["scenario_param"]
        pareto_results = data["pareto_results"]

        # 计算汇总统计
        total_costs = [r['total_cost'] / 1e12 for r in pareto_results]
        finish_times = [r['finish_time'] for r in pareto_results]
        env_impacts = [r['avg_annual_env_impact'] for r in pareto_results]

        # 计算电梯比例
        elevator_ratios = []
        for result in pareto_results:
            yearly_data = result['yearly_data']
            if yearly_data:
                total_elevator = sum([d['elevator_mass'] for d in yearly_data])
                total_rocket = sum([d['rocket_mass'] for d in yearly_data])
                total_mass = total_elevator + total_rocket
                ratio = total_elevator / total_mass if total_mass > 0 else 0
                elevator_ratios.append(ratio * 100)

        save_data["scenario_results"][scenario_name] = {
            "scenario_param": scenario_param,
            "description": get_scenario_description(scenario_param),
            "summary_stats": {
                "num_solutions": len(pareto_results),
                "avg_elevator_ratio": float(np.mean(elevator_ratios)) if elevator_ratios else 0,
                "avg_cost_trillion": float(np.mean(total_costs)) if total_costs else 0,
                "avg_time_years": float(np.mean(finish_times)) if finish_times else 0,
                "avg_env_impact": float(np.mean(env_impacts)) if env_impacts else 0,
                "min_cost": float(min(total_costs)) if total_costs else 0,
                "min_time": float(min(finish_times)) if finish_times else 0,
                "min_env": float(min(env_impacts)) if env_impacts else 0
            },
            "pareto_solutions_count": len(pareto_results)
        }

    # 保存汇总数据
    summary_filename = f"./data/scenarios/scenario_comparison_{timestamp}.json"
    with open(summary_filename, "w", encoding='utf-8') as f:
        json.dump(save_data, f, indent=2, ensure_ascii=False)

    print(f"\nScenario comparison results saved to: {summary_filename}")

    # 保存每个情景的详细数据
    for scenario_name, data in all_scenario_results.items():
        scenario_data = {
            "scenario": scenario_name,
            "scenario_param": data["scenario_param"],
            "description": data["description"],
            "pareto_solutions": []
        }

        pareto_front = data["pareto_front"]
        pareto_results = data["pareto_results"]

        for i, (ind, result) in enumerate(zip(pareto_front, pareto_results)):
            solution_data = {
                "index": i,
                "fitness": {
                    "total_cost": float(result['total_cost']),
                    "finish_time": int(result['finish_time']),
                    "avg_annual_env_impact": float(result['avg_annual_env_impact']),
                    "uniformity": float(result['uniformity'])
                },
                "individual": [float(x) for x in ind]
            }

            scenario_data["pareto_solutions"].append(solution_data)

        scenario_filename = f"./data/scenarios/{scenario_name}_details_{timestamp}.json"
        with open(scenario_filename, "w", encoding='utf-8') as f:
            json.dump(scenario_data, f, indent=2, ensure_ascii=False)

    print(f"Detailed data for each scenario saved to ./data/scenarios/")


# ==================== 主程序 ====================
if __name__ == "__main__":
    print("运行多情景多目标优化分析...")
    print("=" * 70)
    print("优化目标: 总成本, 完成时间, 年平均环境影响")
    print("考虑排放因子随时间指数衰减 (最多衰减到原来的50%)")
    print("三种情景: 火箭主导型, 混合型, 电梯主导型")
    print("=" * 70)

    # 三种情景分别运行
    all_scenario_results = {}

    for scenario_name, scenario_param in SCENARIO_PARAMS.items():
        print("\n" + "=" * 70)
        print(f"情景: {get_scenario_description(scenario_param)}")
        print(f"参数: {scenario_param:.2f}")
        print("=" * 70)

        # 运行NSGA-II算法（传入情景参数）
        pareto_front, pareto_results = nsga2(scenario_param)

        print(f"找到 {len(pareto_results)} 个帕累托最优解")

        # 保存该情景的结果
        all_scenario_results[scenario_name] = {
            "scenario_param": scenario_param,
            "description": get_scenario_description(scenario_param),
            "pareto_front": pareto_front,
            "pareto_results": pareto_results
        }

        # 为该情景生成分析图
        print(f"\n生成情景 '{scenario_name}' 的分析图...")
        plot_scenario_analysis(scenario_name, scenario_param, pareto_results)

        # 绘制帕累托前沿
        print(f"\n生成帕累托前沿图...")
        min_cost_idx, min_time_idx, min_env_idx = plot_actual_pareto_front(pareto_results, scenario_name)

        # 绘制三个关键解的详细运输计划
        print(f"\n生成关键解详细运输计划...")

        # 1. 最低成本解
        print(f"\n1. 最低成本解 (索引 {min_cost_idx}):")
        plot_detailed_transport_plan(min_cost_idx, pareto_front[min_cost_idx], pareto_results[min_cost_idx])

        # 2. 最短时间解
        print(f"\n2. 最短时间解 (索引 {min_time_idx}):")
        plot_detailed_transport_plan(min_time_idx, pareto_front[min_time_idx], pareto_results[min_time_idx])

        # 3. 最低环境影响解
        print(f"\n3. 最低环境影响解 (索引 {min_env_idx}):")
        plot_detailed_transport_plan(min_env_idx, pareto_front[min_env_idx], pareto_results[min_env_idx])

        # 计算并推荐折中解
        print("\n" + "=" * 70)
        print("推荐折中解")
        print("=" * 70)

        # 使用TOPSIS方法找到折中解（三个目标）
        total_costs = [r['total_cost'] for r in pareto_results]
        finish_times = [r['finish_time'] for r in pareto_results]
        env_impacts = [r['avg_annual_env_impact'] for r in pareto_results]

        # 标准化（所有目标都转为越小越好）
        costs_norm = (np.array(total_costs) - min(total_costs)) / (max(total_costs) - min(total_costs) + 1e-10)
        times_norm = (np.array(finish_times) - min(finish_times)) / (max(finish_times) - min(finish_times) + 1e-10)
        env_norm = (np.array(env_impacts) - min(env_impacts)) / (max(env_impacts) - min(env_impacts) + 1e-10)

        # 计算每个解到理想点(0,0,0)的距离
        distances = np.sqrt(costs_norm ** 2 + times_norm ** 2 + env_norm ** 2)
        compromise_idx = np.argmin(distances)

        print(f"\n推荐折中解 (索引 {compromise_idx}):")
        compromise_result = pareto_results[compromise_idx]
        print("  总成本: ${0:,.2f} 万亿美元".format(compromise_result['total_cost'] / 1e12))
        print("  完成时间: {0} 年".format(compromise_result['finish_time']))
        print("  年平均环境影响: {0:,.2f}".format(compromise_result['avg_annual_env_impact']))
        print("  均匀性: {0:.4f}".format(compromise_result['uniformity']))

        # 绘制折中解的运输计划
        plot_detailed_transport_plan(compromise_idx, pareto_front[compromise_idx], compromise_result)

    # 生成三种情景对比图
    print("\n" + "=" * 70)
    print("生成三种情景对比分析图")
    print("=" * 70)
    plot_scenario_comparison(all_scenario_results)

    # 保存所有结果
    save_scenario_results(all_scenario_results)

    print("\n" + "=" * 70)
    print("分析完成")
    print("=" * 70)
    print("\n总结:")
    for scenario_name, data in all_scenario_results.items():
        description = data["description"]
        pareto_results = data["pareto_results"]
        total_costs = [r['total_cost'] / 1e12 for r in pareto_results]
        finish_times = [r['finish_time'] for r in pareto_results]
        env_impacts = [r['avg_annual_env_impact'] for r in pareto_results]

        print(f"\n{scenario_name} ({description}):")
        print(f"  解数量: {len(pareto_results)}")
        print(f"  成本范围: ${min(total_costs):.2f}T - ${max(total_costs):.2f}T")
        print(f"  时间范围: {min(finish_times)} - {max(finish_times)} 年")
        print(f"  环境影响范围: {min(env_impacts):.2e} - {max(env_impacts):.2e}")

    print("\n所有分析完成!")