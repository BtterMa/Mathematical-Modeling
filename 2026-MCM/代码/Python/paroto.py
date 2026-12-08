import numpy as np
import matplotlib.pyplot as plt

# --- 1. 参数设定 (Based on PDF & Context) ---

# 基础参数
POPULATION = 100000
MASS_MATERIALS = 100 * 10**6      # 1亿吨建材
MASS_INITIAL_WATER = 7.6 * 10**6  # 760万吨初始储水

# 运力参数
# 太空电梯 (Space Elevator)
# 假设三个银河港协同工作，参考文档提及的系统总运力或单港运力，此处取系统总运力
# 若按每个港口17.9万吨/年计算，3个港口约为 53.7万吨/年
CAPACITY_ELEVATOR_YEAR = 179000 * 3 
COST_ELEVATOR_PER_KG = 10  # 电梯运营成本极低，假设 $10/kg (主要是电力和维护)

# 传统火箭 (Traditional Rockets)
# 载荷：2050年达150吨
PAYLOAD_ROCKET = 150 
# 成本模型：C(t) = 61281 * e^(-0.118*(t-1980)) + 50
def rocket_cost_per_kg(year):
    return 61281 * np.exp(-0.118 * (year - 1980)) + 50

# 发射频率模型：Logistic增长
# 参考文档图表，2024年约250次，2050年约2000次，上限约3650次
def rocket_launches_per_year(year):
    L = 3650 # 上限
    k = 0.1  # 增长率
    t0 = 2050 # 中值年份
    return L / (1 + np.exp(-k * (year - t0)))

def rocket_capacity_year(year):
    return rocket_launches_per_year(year) * PAYLOAD_ROCKET

# --- 2. 运营期水资源模型 (Recurring Water Model) ---

# 水需求与供给参数
MAKEUP_WATER_MAX = 153000  # 满负荷农业状态下的年度补水需求 (15.3万吨)
# 生活水平因子 L(t): 从生存模式(1)到农业享乐模式(6)
def logistic_L(t, t_mid=2060, k=0.2):
    return 1 + 5 / (1 + np.exp(-k * (t - t_mid)))

# 月球采冰自给率 Phi(t): 0 -> 100%
# 假设2065年技术大规模成熟
def logistic_ISRU(t, t_mining=2065, k=0.3):
    return 1 / (1 + np.exp(-k * (t - t_mining)))

# --- 3. 模拟计算函数 ---

def simulate_construction(target_mass, start_year=2050):
    year = start_year
    accumulated_mass = 0
    total_cost = 0
    history_mass = []
    
    while accumulated_mass < target_mass:
        # 当年运力
        cap_el = CAPACITY_ELEVATOR_YEAR
        cap_ro = rocket_capacity_year(year)
        total_lift = cap_el + cap_ro
        
        # 实际运输量 (不超过剩余需求)
        remaining = target_mass - accumulated_mass
        moved = min(total_lift, remaining)
        
        # 成本计算 (优先使用便宜的电梯，剩下用火箭)
        moved_el = min(cap_el, moved)
        moved_ro = moved - moved_el
        
        cost = (moved_el * 1000 * COST_ELEVATOR_PER_KG) + \
               (moved_ro * 1000 * rocket_cost_per_kg(year))
        
        accumulated_mass += moved
        total_cost += cost
        history_mass.append(accumulated_mass)
        year += 1
        
        if year > 2300: break # 防止死循环
        
    return year - 1, total_cost, history_mass

# --- 4. 执行计算 ---

# 场景A: 仅运输建材 (1亿吨)
end_year_A, cost_A, hist_A = simulate_construction(MASS_MATERIALS)

# 场景B: 建材 + 初始水 (1.076亿吨)
end_year_B, cost_B, hist_B = simulate_construction(MASS_MATERIALS + MASS_INITIAL_WATER)

# 结果分析
delay_years = end_year_B - end_year_A
additional_initial_cost = cost_B - cost_A

# 运营期分析 (从建成后第一年开始)
first_op_year = end_year_B + 1
L_val = logistic_L(first_op_year)
phi_val = logistic_ISRU(first_op_year)
makeup_need = MAKEUP_WATER_MAX * (L_val/6.0) * (1 - phi_val)

# --- 5. 输出结果与绘图 ---
print(f"=== 初始建设阶段对比 ===")
print(f"不含水建设完成年份: {end_year_A} (耗时 {end_year_A - 2050} 年)")
print(f"含水建设完成年份:   {end_year_B} (耗时 {end_year_B - 2050} 年)")
print(f"-> 初始储水造成的工期延误: {delay_years} 年")
print(f"-> 初始储水带来的额外成本: ${additional_initial_cost/1e9:.2f} Billion (十亿美元)")

print(f"\n=== 运营期水资源分析 (Year {first_op_year}) ===")
print(f"当殖民地建成时，月球采冰技术成熟度 (ISRU): {phi_val*100:.2f}%")
print(f"首年地球需补给水量: {makeup_need:.2f} 吨")
print(f"说明: 由于建设周期较长，建成时月球本地采水技术已完全成熟，无需再从地球运水。")

# 绘图
plt.figure(figsize=(10, 6))
years_A = np.arange(2050, 2050 + len(hist_A))
years_B = np.arange(2050, 2050 + len(hist_B))

plt.plot(years_A, np.array(hist_A)/1e6, label='Scenario A: Materials Only (100M t)', linestyle='--')
plt.plot(years_B, np.array(hist_B)/1e6, label='Scenario B: Materials + Water (107.6M t)', linewidth=2)
plt.axhline(100, color='gray', alpha=0.5, linestyle=':')
plt.axhline(107.6, color='red', alpha=0.5, linestyle=':', label='Target: 107.6M t')

plt.title('Impact of Initial Water Transport on Construction Timeline')
plt.xlabel('Year')
plt.ylabel('Cumulative Mass Transported (Million Tons)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()