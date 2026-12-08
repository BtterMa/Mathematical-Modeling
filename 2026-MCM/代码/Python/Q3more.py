import json
import math
import random
import numpy as np
import matplotlib.pyplot as plt

# 设置字体
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

# ==================== 1. 全局参数设置 ====================

class GlobalParameters:
    """集中管理所有参数，避免全局变量混乱"""
    
    # 时间参数
    PHASE2_START = 2150
    PHASE2_END = 2200
    PHASE2_YEARS = PHASE2_END - PHASE2_START
    
    # 动态人口模型参数
    K_POP = 500000       # 环境承载力
    P0_POP = 100000      # 初始人口
    R_GROWTH = 0.05      # 人口增长率
    
    # 用水标准
    DAILY_PER_CAPITA_MOON = 50  # 加仑/人/天
    GALLON_TO_CUBIC_METER = 0.00378541
    WATER_DENSITY = 1.0
    GALLON_TO_TON = GALLON_TO_CUBIC_METER * WATER_DENSITY
    WATER_RECOVERY_RATE_BASE = 0.90
    
    # 各部门用水系数
    AGRICULTURE_FACTOR = 6.0
    INDUSTRIAL_FACTOR = 1.0
    OXYGEN_FACTOR = 0.5
    COOLING_FACTOR = 0.3
    OTHER_FACTOR = 0.2
    
    # 运输系统参数
    N_E = 3
    C_E = 179000
    C0 = N_E * C_E  # 电梯总运力
    C_R = 500000    # 火箭总运力
    
    # 成本参数
    C_E0 = 200000
    C_R0 = 1000000
    C_E_MIN = 50000
    C_R_MIN = 200000
    ALPHA_E = 0.08
    ALPHA_R = 0.08
    
    # 失败概率参数
    P_R_BASE = 0.05
    P_E1_BASE = 0.04
    P_E2_BASE = 0.03
    BETA_R = 0.05
    BETA_E1 = 0.04
    BETA_E2 = 0.03
    C_PUNISH_R = 5000000
    C_PUNISH_E1 = 3000000
    C_PUNISH_E2 = 2000000
    
    # 遗传算法参数
    POPULATION_SIZE = 100
    GENERATIONS = 500
    CROSSOVER_RATE = 0.8
    MUTATION_RATE = 0.15
    ELITE_SIZE = 10
    TOURNAMENT_SIZE = 3  # 新增：锦标赛选择大小

params = GlobalParameters()

# ==================== 2. 核心数学模型 ====================

def predict_dynamic_demand(year, start_year=params.PHASE2_START):
    """基于Logistic人口增长模型预测当年的净水需求"""
    t = year - start_year
    
    # 数值稳定的Logistic计算
    exp_term = np.exp(-params.R_GROWTH * t)
    # 避免除零错误
    if exp_term == 0:
        current_pop = params.K_POP
    else:
        current_pop = params.K_POP / (1 + (params.K_POP / params.P0_POP - 1) * exp_term)
    
    # 技术进步导致人均用水微调
    efficiency_factor = max(0.8, 1.0 - 0.002 * t)
    
    # 计算基础生活用水
    daily_gallon = params.DAILY_PER_CAPITA_MOON * current_pop * efficiency_factor
    annual_domestic_ton = daily_gallon * 365 * params.GALLON_TO_TON
    
    # 加上各部门系数
    total_sector_factor = 1 + params.AGRICULTURE_FACTOR + params.INDUSTRIAL_FACTOR + \
                          params.OXYGEN_FACTOR + params.COOLING_FACTOR + params.OTHER_FACTOR
    gross_demand = annual_domestic_ton * total_sector_factor
    
    # 动态回收率
    current_recovery = min(0.98, params.WATER_RECOVERY_RATE_BASE + 0.001 * t)
    
    # 净需求
    net_demand = gross_demand * (1 - current_recovery)
    
    return float(net_demand), float(current_pop)

def failure_probability(year, base_prob, beta):
    """计算随时间递减的失败概率"""
    t = year - 2050
    min_prob = base_prob * 0.1
    decayed_prob = base_prob * math.exp(-beta * t)
    return max(decayed_prob, min_prob)

def calculate_effective_capacity(year):
    """计算考虑风险后的有效运力"""
    P_e1 = failure_probability(year, params.P_E1_BASE, params.BETA_E1)
    P_e2 = failure_probability(year, params.P_E2_BASE, params.BETA_E2)
    effective_elevator = params.C0 * (1 - P_e1) * (1 - P_e2)
    
    P_r = failure_probability(year, params.P_R_BASE, params.BETA_R)
    effective_rocket = params.C_R * (1 - P_r)
    return float(effective_elevator), float(effective_rocket)

def unit_transport_cost(year):
    """计算单位成本（含风险惩罚期望值）"""
    t = year - 2050
    
    # 空间电梯基础成本
    c_e_base = params.C_E_MIN + (params.C_E0 - params.C_E_MIN) * (1 + t) ** (-params.ALPHA_E)
    
    # 空间电梯综合成本
    P_e1 = failure_probability(year, params.P_E1_BASE, params.BETA_E1)
    P_e2 = failure_probability(year, params.P_E2_BASE, params.BETA_E2)
    c_e_total = c_e_base * (1 + P_e1 + P_e2) + P_e1 * params.C_PUNISH_E1 + P_e2 * params.C_PUNISH_E2
    
    # 火箭基础成本
    c_r_base = params.C_R_MIN + (params.C_R0 - params.C_R_MIN) * (1 + t) ** (-params.ALPHA_R)
    
    # 火箭综合成本
    P_r = failure_probability(year, params.P_R_BASE, params.BETA_R)
    c_r_total = (1 + P_r) * c_r_base + P_r * params.C_PUNISH_R
    
    return float(c_e_total), float(c_r_total)

# ==================== 3. 蓄水池控制系统 ====================

class ReservoirSystem:
    def __init__(self, max_capacity, initial_ratio=0.5):
        self.max_ws = max_capacity
        self.current_ws = max_capacity * initial_ratio
        self.target_ratio = 0.8
        self.lambda_fill = 0.2
        self.min_safety_level = max_capacity * 0.1  # 新增：最低安全水位

    def get_transport_target(self, predicted_demand):
        """计算运输目标量"""
        target_ws_level = self.max_ws * self.target_ratio
        gap = target_ws_level - self.current_ws
        
        # 基础需求 + 补货量
        w_target = predicted_demand + self.lambda_fill * gap
        
        # 确保不低于最低安全水位需求
        safety_gap = self.current_ws - self.min_safety_level
        if safety_gap < 0:
            w_target += abs(safety_gap)
            
        return max(0, w_target)

    def update_state(self, actual_supply, actual_demand):
        """更新物理状态"""
        start_ws = self.current_ws
        self.current_ws = start_ws + actual_supply - actual_demand
        
        overflow = 0.0
        shortage = 0.0
        
        # 边界处理
        if self.current_ws > self.max_ws:
            overflow = self.current_ws - self.max_ws
            self.current_ws = self.max_ws
            
        if self.current_ws < 0:
            shortage = abs(self.current_ws)
            self.current_ws = 0
            
        return self.current_ws, overflow, shortage

# ==================== 4. 优化器（遗传算法） ====================

class WaterTransportOptimizer:
    def __init__(self, years=params.PHASE2_YEARS):
        self.years = years
        # 估算最大库存容量
        first_demand, _ = predict_dynamic_demand(params.PHASE2_START)
        self.reservoir_capacity = first_demand * 20

    def initialize_population(self):
        """初始化种群"""
        population = []
        for _ in range(params.POPULATION_SIZE):
            # 使用更智能的初始化策略
            individual = []
            for year_idx in range(self.years):
                # 早期年份偏向电梯，后期根据技术成熟度调整
                if year_idx < 10:
                    individual.append(random.uniform(0.6, 0.9))
                elif year_idx < 30:
                    individual.append(random.uniform(0.4, 0.8))
                else:
                    individual.append(random.uniform(0.3, 0.7))
            population.append(individual)
        return population

    def tournament_selection(self, evaluations, k=params.TOURNAMENT_SIZE):
        """锦标赛选择"""
        selected = random.sample(evaluations, k)
        return min(selected, key=lambda x: x['fitness'])

    def evaluate_individual(self, individual):
        """评估个体适应度"""
        reservoir = ReservoirSystem(self.reservoir_capacity, initial_ratio=0.5)
        
        total_cost = 0.0
        total_penalty = 0.0
        yearly_data = []
        shortage_years = 0
        
        for i, year in enumerate(range(params.PHASE2_START, params.PHASE2_END)):
            try:
                # 1. 预测需求
                demand, pop = predict_dynamic_demand(year)
                
                # 2. 蓄水池控制器计算目标运量
                w_target = reservoir.get_transport_target(demand)
                
                # 3. 基因解码：获取分配比例
                alpha = np.clip(individual[i], 0, 1)
                
                # 4. 计划分配
                w_elevator_plan = w_target * alpha
                w_rocket_plan = w_target * (1 - alpha)
                
                # 5. 运力限制
                cap_e, cap_r = calculate_effective_capacity(year)
                w_e_actual = min(w_elevator_plan, cap_e)
                w_r_actual = min(w_rocket_plan, cap_r)
                
                actual_supply = w_e_actual + w_r_actual
                
                # 6. 计算成本
                c_e, c_r = unit_transport_cost(year)
                year_cost = (w_e_actual * c_e) + (w_r_actual * c_r)
                total_cost += year_cost
                
                # 7. 更新物理状态
                ws_level, overflow, shortage = reservoir.update_state(actual_supply, demand)
                
                # 8. 惩罚计算（更温和的惩罚函数）
                if shortage > 0:
                    shortage_years += 1
                    # 使用二次惩罚，避免数值过大
                    shortage_penalty = shortage * (1e6 + 1e4 * shortage_years)
                    total_penalty += shortage_penalty
                
                if overflow > 0:
                    overflow_penalty = overflow * c_e * 0.5
                    total_penalty += overflow_penalty
                
                yearly_data.append({
                    'year': year,
                    'demand': float(demand),
                    'population': float(pop),
                    'w_target': float(w_target),
                    'alpha': float(alpha),
                    'elevator_actual': float(w_e_actual),
                    'rocket_actual': float(w_r_actual),
                    'cost': float(year_cost),
                    'ws_level': float(ws_level),
                    'shortage': float(shortage),
                    'overflow': float(overflow),
                    'cap_e': float(cap_e),
                    'cap_r': float(cap_r)
                })
                
            except Exception as e:
                print(f"Error evaluating year {year}: {e}")
                return {'fitness': float('inf'), 'total_cost': float('inf'), 
                        'total_penalty': float('inf'), 'yearly_data': []}
        
        # 添加平滑性惩罚（避免分配比例剧烈变化）
        smoothness_penalty = 0
        for i in range(1, len(individual)):
            smoothness_penalty += abs(individual[i] - individual[i-1]) * 1000
        
        final_fitness = total_cost + total_penalty + smoothness_penalty
        
        return {
            'fitness': float(final_fitness),
            'total_cost': float(total_cost),
            'total_penalty': float(total_penalty),
            'shortage_years': shortage_years,
            'yearly_data': yearly_data,
            'individual': individual
        }

    def crossover(self, parent1, parent2):
        """交叉操作"""
        if random.random() < params.CROSSOVER_RATE:
            # 多点交叉
            points = sorted(random.sample(range(1, len(parent1)), 2))
            child1 = parent1[:points[0]] + parent2[points[0]:points[1]] + parent1[points[1]:]
            child2 = parent2[:points[0]] + parent1[points[0]:points[1]] + parent2[points[1]:]
            return child1, child2
        return parent1[:], parent2[:]

    def mutate(self, individual):
        """变异操作"""
        for i in range(len(individual)):
            if random.random() < params.MUTATION_RATE:
                # 自适应变异幅度
                mutation_strength = 0.1 * (1 - i/len(individual))  # 后期变异幅度减小
                change = random.gauss(0, mutation_strength)
                individual[i] = np.clip(individual[i] + change, 0, 1)
        return individual

    def optimize(self):
        """主优化过程"""
        print("Starting Genetic Algorithm with Reservoir Control...")
        population = self.initialize_population()
        best_solution = None
        best_fitness = float('inf')
        history = []
        convergence_counter = 0
        
        for gen in range(params.GENERATIONS):
            # 评估种群
            evaluations = []
            for ind in population:
                eval_result = self.evaluate_individual(ind)
                evaluations.append(eval_result)
            
            # 寻找最优
            for eval_res in evaluations:
                if eval_res['fitness'] < best_fitness:
                    best_fitness = eval_res['fitness']
                    best_solution = eval_res
                    convergence_counter = 0
                else:
                    convergence_counter += 1
            
            history.append(best_fitness)
            
            # 检查收敛
            if convergence_counter > 50 and gen > 100:
                print(f"Converged at generation {gen}")
                break
            
            # 精英保留
            sorted_evals = sorted(evaluations, key=lambda x: x['fitness'])
            elites = [e['individual'] for e in sorted_evals[:params.ELITE_SIZE]]
            new_population = elites[:]
            
            # 使用锦标赛选择进行繁殖
            while len(new_population) < params.POPULATION_SIZE:
                parent1 = self.tournament_selection(evaluations)['individual']
                parent2 = self.tournament_selection(evaluations)['individual']
                child1, child2 = self.crossover(parent1, parent2)
                new_population.append(self.mutate(child1))
                if len(new_population) < params.POPULATION_SIZE:
                    new_population.append(self.mutate(child2))
            
            population = new_population
            
            if gen % 50 == 0:
                print(f"Gen {gen}: Cost=${best_solution['total_cost']/1e12:.3f}T | "
                      f"Penalty={best_solution['total_penalty']:.1f} | "
                      f"Shortage Years={best_solution.get('shortage_years', 0)}")
        
        return best_solution, history

# ==================== 5. 可视化绘图 ====================

def plot_results(solution, history):
    """绘制结果图表"""
    data = solution['yearly_data']
    years = [d['year'] for d in data]
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # (a) 堆叠柱状图
    ax1 = axes[0, 0]
    e_mass = [d['elevator_actual'] for d in data]
    r_mass = [d['rocket_actual'] for d in data]
    demand = [d['demand'] for d in data]
    
    ax1.bar(years, e_mass, label='Space Elevator', color='#1f77b4', alpha=0.8)
    ax1.bar(years, r_mass, bottom=e_mass, label='Rocket System', color='#ff7f0e', alpha=0.8)
    ax1.plot(years, demand, 'r--', linewidth=2, label='Annual Demand')
    
    ax1.set_title('(a) Optimized Transport Plan vs Demand')
    ax1.set_ylabel('Mass (Tons)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # (b) 成本分析
    ax2 = axes[0, 1]
    costs = [d['cost']/1e9 for d in data]
    ax2.plot(years, costs, color='green', marker='o', markersize=3)
    ax2.set_title('(b) Annual Transport Cost')
    ax2.set_ylabel('Cost ($B)')
    ax2.grid(True, alpha=0.3)
    
    # (c) 蓄水池水位变化
    ax3 = axes[1, 0]
    ws_level = [d['ws_level'] for d in data]
    shortage = [d['shortage'] for d in data]
    
    ax3.plot(years, ws_level, color='#2ca02c', linewidth=2, label='Inventory Level')
    ax3.fill_between(years, ws_level, color='#2ca02c', alpha=0.2)
    
    # 添加目标水位线
    target_level = [max([d['ws_level'] for d in data]) * 0.8] * len(years)
    ax3.plot(years, target_level, 'b--', alpha=0.5, label='Target Level (80%)')
    
    if max(shortage) > 0:
        ax3.bar(years, shortage, color='red', alpha=0.5, label='Water Shortage')
        
    ax3.set_title('(c) Reservoir Inventory Dynamics')
    ax3.set_ylabel('Storage Level (Tons)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # (d) 决策变量 Alpha 分布
    ax4 = axes[1, 1]
    alpha = [d['alpha'] for d in data]
    ax4.plot(years, alpha, color='purple', linestyle='-', linewidth=2)
    ax4.scatter(years, alpha, s=20, color='purple', zorder=5)
    ax4.set_ylim(0, 1.1)
    ax4.set_title('(d) Elevator Allocation Ratio (alpha)')
    ax4.set_ylabel('Ratio (0=Rocket, 1=Elevator)')
    ax4.set_xlabel('Year')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('q31_final_results.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # 收敛曲线
    plt.figure(figsize=(10, 5))
    plt.plot(history)
    plt.title('GA Optimization Convergence History')
    plt.xlabel('Generation')
    plt.ylabel('Total Loss (Cost + Penalty)')
    plt.grid(True)
    plt.savefig('q31_convergence.png', dpi=300, bbox_inches='tight')
    plt.show()

# ==================== 6. 主程序入口 ====================

if __name__ == "__main__":
    print("="*80)
    print("  MOON COLONY WATER SUPPLY CHAIN OPTIMIZATION (Dynamic + PID + GA)  ")
    print("="*80)
    
    try:
        # 1. 初始化优化器
        optimizer = WaterTransportOptimizer()
        
        # 2. 运行优化
        best_solution, history = optimizer.optimize()
        
        # 3. 结果统计
        total_delivered = sum([d['elevator_actual'] + d['rocket_actual'] for d in best_solution['yearly_data']])
        total_demand = sum([d['demand'] for d in best_solution['yearly_data']])
        avg_alpha = np.mean([d['alpha'] for d in best_solution['yearly_data']])
        
        print("\n" + "="*80)
        print("  FINAL RESULTS SUMMARY  ")
        print("="*80)
        print(f"Total Cost (50 Years): ${best_solution['total_cost']/1e12:.3f} Trillion")
        print(f"Average Annual Cost: ${best_solution['total_cost']/50/1e9:.2f} Billion")
        print(f"Total Water Delivered: {total_delivered:,.0f} tons")
        print(f"Total Demand: {total_demand:,.0f} tons")
        print(f"Average Alpha (Elevator Ratio): {avg_alpha:.3f}")
        print(f"Penalty Score: {best_solution['total_penalty']:.0f}")
        print(f"Shortage Years: {best_solution.get('shortage_years', 0)}")
        
        # 4. 绘图
        plot_results(best_solution, history)
        
        # 5. 保存数据
        with open('q31_final_data.json', 'w') as f:
            # 确保所有数据可序列化
            serializable_solution = {
                'total_cost': float(best_solution['total_cost']),
                'total_penalty': float(best_solution['total_penalty']),
                'shortage_years': best_solution.get('shortage_years', 0),
                'individual': [float(x) for x in best_solution['individual']],
                'yearly_data': best_solution['yearly_data']
            }
            json.dump(serializable_solution, f, indent=4, default=str)
            print("\nData saved to q31_final_data.json")
            
    except Exception as e:
        print(f"Error in main execution: {e}")
        import traceback
        traceback.print_exc()