import matplotlib.pyplot as plt
import numpy as np
import random
import math
import copy

# ==================== 全局设置 ====================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
try:
    plt.rcParams['font.family'] = 'SimHei'
except:
    plt.rcParams['font.family'] = 'Times New Roman'

# ==================== 核心参数 (保持不变) ====================
M_total = 1e8
start_year = 2050
T_max = 500

N_e = 3
C_e_base = 179000
C0_SE = N_e * C_e_base
c_e0 = 200000
c_e_min = 20000
alpha_e = 0.05

R_L = 10000.0
R_k = 0.1024
R_t0 = 2060.25
PAYLOAD_PER_LAUNCH = 150
C_A = 60030.0
C_k = 0.1295
C_min_kg = 50.0

# ==================== 物理模型函数 (保持不变) ====================
def get_rocket_capacity(year):
    return (R_L / (1 + np.exp(-R_k * (year - R_t0)))) * PAYLOAD_PER_LAUNCH

def get_rocket_cost_per_ton(year):
    cost_per_kg = C_A * np.exp(-C_k * (year - 1980)) + C_min_kg
    return cost_per_kg * 1000.0

def get_elevator_cost_per_ton(year_idx):
    return c_e_min + (c_e0 - c_e_min) * (1 + year_idx) ** (-alpha_e)

# ==================== MOPSO 参数设置 ====================
SEGMENT = 5
N_SEG = T_max // SEGMENT
DIMENSION = N_SEG * 2  # 粒子维度

POPULATION_SIZE = 100  # 粒子数量
ITERATIONS = 200       # 迭代次数
ARCHIVE_SIZE = 100     # 外部档案最大容量

# PSO 核心参数
W = 0.5   # 惯性权重 (Inertia Weight)
C1 = 1.5  # 个人学习因子 (Personal Learning Coefficient)
C2 = 1.5  # 社会学习因子 (Social Learning Coefficient)

# ==================== 粒子类定义 ====================
class Particle:
    def __init__(self, dim):
        # 位置: 0.0 - 1.0 之间的随机数
        self.position = np.random.rand(dim)
        # 速度: 初始化为较小的值
        self.velocity = np.random.uniform(-0.1, 0.1, dim)
        
        # 目标函数值 [Cost, Time]
        self.cost = float('inf')
        self.time = float('inf')
        
        # 个体历史最优 (pBest)
        self.pbest_pos = self.position.copy()
        self.pbest_cost = float('inf')
        self.pbest_time = float('inf')

    def update_pbest(self, new_cost, new_time):
        """
        更新个体最优：如果新解支配旧解，或者随机接受（在互不支配时）
        """
        dominate_new = False
        dominate_old = False
        
        # 检查支配关系
        if (new_cost <= self.pbest_cost and new_time <= self.pbest_time) and \
           (new_cost < self.pbest_cost or new_time < self.pbest_time):
            dominate_new = True
            
        if (self.pbest_cost <= new_cost and self.pbest_time <= new_time) and \
           (self.pbest_cost < new_cost or self.pbest_time < new_time):
            dominate_old = True
            
        # 逻辑：如果新解更好，或者互不支配(随机更新)，则更新 pBest
        if dominate_new:
            self.pbest_pos = self.position.copy()
            self.pbest_cost = new_cost
            self.pbest_time = new_time
        elif not dominate_old: # 互不支配
            if random.random() < 0.5:
                self.pbest_pos = self.position.copy()
                self.pbest_cost = new_cost
                self.pbest_time = new_time

# ==================== 评估函数 (保持不变) ====================
def decode(position):
    x_e_seq = []
    x_r_seq = []
    for k in range(N_SEG):
        ratio_e = position[2 * k]
        ratio_r = position[2 * k + 1]
        for _ in range(SEGMENT):
            x_e_seq.append(ratio_e)
            x_r_seq.append(ratio_r)
    return x_e_seq, x_r_seq

def evaluate(position):
    # 这里的逻辑与之前完全一致
    ratio_e_seq, ratio_r_seq = decode(position)
    total_transported = 0
    total_cost = 0
    finish_year_idx = T_max
    
    for t in range(T_max):
        current_year = start_year + t
        cap_e_max = C0_SE 
        cap_r_max = get_rocket_capacity(current_year)
        
        actual_e = cap_e_max * ratio_e_seq[t]
        actual_r = cap_r_max * ratio_r_seq[t]
        
        yearly_mass = actual_e + actual_r
        total_transported += yearly_mass
        
        cost_unit_e = get_elevator_cost_per_ton(t)
        cost_unit_r = get_rocket_cost_per_ton(current_year)
        
        total_cost += actual_e * cost_unit_e + actual_r * cost_unit_r
        
        if total_transported >= M_total:
            finish_year_idx = t + 1
            break
            
    if total_transported < M_total:
        missing = M_total - total_transported
        penalty_cost = missing * 2000000
        penalty_time = (missing / C0_SE) * 2
        return total_cost + penalty_cost, finish_year_idx + penalty_time
    
    return total_cost, finish_year_idx

# ==================== MOPSO 核心逻辑 ====================

def update_archive(archive, particle):
    """
    更新外部档案：
    1. 如果粒子被档案中的解支配，忽略。
    2. 如果粒子支配档案中的解，删除被支配的解，加入粒子。
    3. 如果互不支配，加入粒子。
    4. 如果档案满了，随机删除（简化策略，标准MOPSO用网格法）。
    """
    p_cost = particle.cost
    p_time = particle.time
    p_pos = particle.position.copy()
    
    to_remove = []
    is_dominated = False
    
    for sol in archive:
        s_cost, s_time, _ = sol
        # 如果档案中的解支配粒子
        if (s_cost <= p_cost and s_time <= p_time) and (s_cost < p_cost or s_time < p_time):
            is_dominated = True
            break
        # 如果粒子支配档案中的解
        if (p_cost <= s_cost and p_time <= s_time) and (p_cost < s_cost or p_time < s_time):
            to_remove.append(sol)
            
    if is_dominated:
        return archive
        
    # 移除被支配的旧解
    for item in to_remove:
        archive.remove(item)
        
    # 加入新解
    # 避免重复加入极其相似的解
    is_duplicate = False
    for sol in archive:
        if abs(sol[0] - p_cost) < 1e-4 and abs(sol[1] - p_time) < 1e-4:
            is_duplicate = True
            break
    if not is_duplicate:
        archive.append((p_cost, p_time, p_pos))
        
    # 维护档案大小 (简单的随机剔除，保留边界解会更好，但这里做简化)
    if len(archive) > ARCHIVE_SIZE:
        archive.pop(random.randint(0, len(archive)-1))
        
    return archive

def select_leader(archive):
    """
    从档案中选择全局最优 (gBest)。
    为了保持多样性，采用轮盘赌或随机选择。
    这里使用简单的随机选择。
    """
    if not archive:
        return None
    selected = random.choice(archive)
    return selected[2] # 返回 Position

# ==================== 主程序 ====================
if __name__ == "__main__":
    print("启动 MOPSO (多目标粒子群) 优化...")
    
    # 1. 初始化种群
    particles = [Particle(DIMENSION) for _ in range(POPULATION_SIZE)]
    archive = [] # 存储 (cost, time, position)
    
    # 2. 初始评估
    for p in particles:
        p.cost, p.time = evaluate(p.position)
        p.update_pbest(p.cost, p.time)
        archive = update_archive(archive, p)
        
    # 3. 迭代循环
    for it in range(ITERATIONS):
        w_dynamic = W * (1 - it / ITERATIONS) # 动态惯性权重
        
        for p in particles:
            # 选择领路人 (gBest)
            leader_pos = select_leader(archive)
            if leader_pos is None: leader_pos = p.pbest_pos
            
            # === PSO 核心公式 ===
            r1 = np.random.rand(DIMENSION)
            r2 = np.random.rand(DIMENSION)
            
            # 更新速度
            # v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)
            new_velocity = (w_dynamic * p.velocity) + \
                           (C1 * r1 * (p.pbest_pos - p.position)) + \
                           (C2 * r2 * (leader_pos - p.position))
            
            # 限制速度 (防止飞出太远)
            new_velocity = np.clip(new_velocity, -0.2, 0.2)
            p.velocity = new_velocity
            
            # 更新位置
            new_position = p.position + new_velocity
            # 边界处理 (0.0 - 1.0)
            new_position = np.clip(new_position, 0.0, 1.0)
            p.position = new_position
            
            # 评估与更新
            cost, time = evaluate(p.position)
            p.cost = cost
            p.time = time
            
            # 更新 pBest
            p.update_pbest(cost, time)
            
            # 更新 Archive (gBest Pool)
            archive = update_archive(archive, p)
            
        if it % 20 == 0:
            # 提取当前 Archive 中的最优成本
            costs = [sol[0] for sol in archive if sol[1] < T_max]
            min_c = min(costs)/1e12 if costs else 0
            print(f"Iteration {it}: Archive Size = {len(archive)}, Min Cost = {min_c:.2f}T")

    # ==================== 结果可视化 (与之前一致) ====================
    print("\nMOPSO 优化完成，正在绘图...")
    
    # 提取 Pareto 前沿数据
    # Archive 中的解已经是帕累托最优的
    # 按成本排序
    sorted_archive = sorted(archive, key=lambda x: x[0])
    
    p_costs = [sol[0]/1e12 for sol in sorted_archive]
    p_times = [sol[1] for sol in sorted_archive]
    
    # 1. 绘制 Pareto 前沿
    plt.figure(figsize=(10, 6))
    plt.plot(p_costs, p_times, 'b-o', linewidth=2, markersize=6, label='MOPSO Pareto Front')
    
    plt.xlabel('总成本 (万亿美元)', fontsize=12)
    plt.ylabel('完工时间 (年)', fontsize=12)
    plt.title('MOPSO 优化结果：成本 vs 时间', fontsize=14, fontweight='bold')
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.savefig('pareto_front_mopso.png')
    plt.show()
    
    # 2. 寻找 Knee Point
    min_c, max_c = min(p_costs), max(p_costs)
    min_t, max_t = min(p_times), max(p_times)
    
    best_idx = -1
    min_dist = float('inf')
    
    for i, (c, t) in enumerate(zip(p_costs, p_times)):
        norm_c = (c - min_c) / (max_c - min_c + 1e-8)
        norm_t = (t - min_t) / (max_t - min_t + 1e-8)
        dist = norm_c**2 + norm_t**2
        if dist < min_dist:
            min_dist = dist
            best_idx = i
            
    knee_sol_data = sorted_archive[best_idx]
    knee_pos = knee_sol_data[2]
    
    print(f"\n推荐折中方案 (Knee Point):")
    print(f"成本: {knee_sol_data[0]/1e12:.4f} 万亿美元")
    print(f"时间: {knee_sol_data[1]:.2f} 年")
    
    # 3. 绘制调度图
    ratio_e, ratio_r = decode(knee_pos)
    years = []
    mass_e = []
    mass_r = []
    
    total_m = 0
    for t in range(int(knee_sol_data[1]) + 2):
        curr_y = start_year + t
        cap_r = get_rocket_capacity(curr_y)
        
        act_e = C0_SE * ratio_e[min(t, len(ratio_e)-1)]
        act_r = cap_r * ratio_r[min(t, len(ratio_r)-1)]
        
        years.append(curr_y)
        mass_e.append(act_e)
        mass_r.append(act_r)
        
        total_m += act_e + act_r
        if total_m >= M_total:
            break
            
    plt.figure(figsize=(12, 5))
    plt.bar(years, mass_e, label='太空电梯 (SE)', alpha=0.7)
    plt.bar(years, mass_r, bottom=mass_e, label='火箭 (Rocket)', alpha=0.7)
    cap_r_curve = [get_rocket_capacity(y) for y in years]
    plt.plot(years, cap_r_curve, 'r--', label='火箭理论上限', linewidth=2)
    
    plt.xlabel('年份')
    plt.ylabel('年运输量 (吨)')
    plt.title(f'MOPSO 最优折中方案 (完工: {knee_sol_data[1]:.1f}年)', fontsize=14)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    plt.savefig('schedule_knee_mopso.png')
    plt.show()