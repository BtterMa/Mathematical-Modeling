import matplotlib.pyplot as plt
import numpy as np
import random
import json

# 设置中文字体和字体大小
plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['axes.unicode_minus'] = False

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


# ==================== 成本模型 ====================
def unit_cost(t, c0, c_min, alpha):
    return c_min + (c0 - c_min) * (1 + t) ** (-alpha)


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
        x_e = min(x_e_seq[t], C0)
        x_r = min(x_r_seq[t], C_r)

        yearly_mass = x_e + x_r
        total_transported += yearly_mass

        c_e = unit_cost(t, c_e0, c_e_min, alpha_e)
        c_r = unit_cost(t, c_r0, c_r_min, alpha_r)

        total_cost += c_e * x_e + c_r * x_r

        if total_transported >= M_total:
            finish_time = t + 1
            break

    # 归一化
    cost_norm = total_cost / (M_total * c_r0)
    time_norm = finish_time / T_max

    # 时间未完成惩罚
    penalty = 0
    if total_transported < M_total:
        penalty = 20 * (M_total - total_transported) / M_total

    return w_cost * cost_norm + w_time * time_norm + penalty


# ==================== 绘图函数 ====================
def plot_schedule(best_ind):
    """
    分别绘制：
    1. 年度运输量变化图
    2. 年度运输成本变化图
    """
    x_e_seq, x_r_seq = decode(best_ind)

    # 计算每年的运输量和成本
    years = []
    elevator_mass = []
    rocket_mass = []
    elevator_cost = []
    rocket_cost = []
    total_mass = 0

    for t in range(T_max):
        x_e = min(x_e_seq[t], C0)
        x_r = min(x_r_seq[t], C_r)

        c_e = unit_cost(t, c_e0, c_e_min, alpha_e)
        c_r = unit_cost(t, c_r0, c_r_min, alpha_r)

        years.append(start_year + t)
        elevator_mass.append(x_e)
        rocket_mass.append(x_r)
        elevator_cost.append(c_e * x_e / 1e12)  # trillion
        rocket_cost.append(c_r * x_r / 1e12)    # trillion

        total_mass += x_e + x_r
        if total_mass >= M_total:
            break

    # ==================== 图1：运输量 ====================
    plt.figure(figsize=(10, 5))
    plt.plot(years, elevator_mass, linewidth=2, label="Space Elevator")
    plt.plot(years, rocket_mass, linewidth=2, linestyle="--", label="Rocket System")

    plt.xlabel("Year", fontsize=12, fontname="Times New Roman")
    plt.ylabel("Annual Transport Mass (ton)", fontsize=12, fontname="Times New Roman")
    plt.title("Annual Transport Mass by System",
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
    plt.title("Annual Transport Cost by System",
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
        x_e = min(x_e_seq[t], C0)
        x_r = min(x_r_seq[t], C_r)

        # 单位成本
        c_e = unit_cost(t, c_e0, c_e_min, alpha_e)
        c_r = unit_cost(t, c_r0, c_r_min, alpha_r)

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
            break

# ==================== 主程序 ====================
if __name__ == "__main__":
    print("Running Genetic Algorithm Optimization...\n")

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