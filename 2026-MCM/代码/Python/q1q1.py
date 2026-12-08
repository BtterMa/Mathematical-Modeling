import numpy as np
import matplotlib.pyplot as plt
from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.operators.sampling.rnd import FloatRandomSampling
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.termination import get_termination

# ==========================================
# 1. 物理模型与参数定义 (MCM Problem B)
# ==========================================
CONSTANTS = {
    'TOTAL_MATERIAL': 1e8,       # 目标：1亿公吨
    'CAP_SE_YEAR': 179000 * 3,   # 太空电梯年运力 (53.7万吨)
    'CAP_R_MAX_YEAR': 1500000,   # 火箭最大年运力 (150万吨)
    'COST_SE_UNIT': 100,         # 电梯运维成本 (单位: k$/ton)
    'COST_R_BASE': 5000,         # 火箭基础成本 (单位: k$/ton)
    'LEARNING_RATE': 0.15,       # 学习曲线指数 (alpha)
    'ENV_TAX_RATE': 0.20         # 环境税率
}

class MoonColonyAdvanced(ElementwiseProblem):
    def __init__(self):
        # 决策变量: 5个维度的向量，分别代表项目完成度在 0-20%, 20-40%, ..., 80-100% 时的火箭投入比例
        super().__init__(n_var=5, n_obj=2, n_constr=0, xl=0.0, xu=1.0)

    def _simulate(self, x):
        """
        核心仿真引擎：输入策略 x，输出 (时间, 成本, 历史数据)
        """
        rocket_ratios = x
        current_material = 0.0
        year = 0
        total_cost = 0.0
        
        # 记录历史数据用于绘图
        history = {'year': [], 'se': [], 'rocket': []}
        
        max_years = 500  # 安全上限
        
        while current_material < CONSTANTS['TOTAL_MATERIAL'] and year < max_years:
            year += 1
            
            # 1. 确定当前处于哪个工程阶段 (0~4)
            progress = current_material / CONSTANTS['TOTAL_MATERIAL']
            stage_idx = min(int(progress * 5), 4)
            
            # 2. 获取当前阶段的火箭投入决策
            u_rocket = rocket_ratios[stage_idx]
            
            # 3. 计算运力
            eff_se = CONSTANTS['CAP_SE_YEAR']
            eff_rocket = CONSTANTS['CAP_R_MAX_YEAR'] * u_rocket
            
            delivered = eff_se + eff_rocket
            
            # 4. 边界处理：最后一年精确计算
            if current_material + delivered > CONSTANTS['TOTAL_MATERIAL']:
                delivered = CONSTANTS['TOTAL_MATERIAL'] - current_material
                # 按比例折算当年的投入成本
                scale_factor = delivered / (eff_se + eff_rocket + 1e-9)
                eff_se *= scale_factor
                eff_rocket *= scale_factor
            
            current_material += delivered
            
            # 5. 成本计算 (含学习曲线)
            # Cost_Rocket(t) = Base * t^(-alpha) * (1 + Tax)
            unit_cost_r = CONSTANTS['COST_R_BASE'] * (year ** -CONSTANTS['LEARNING_RATE']) * (1 + CONSTANTS['ENV_TAX_RATE'])
            nominal_cost = (eff_se * CONSTANTS['COST_SE_UNIT']) + (eff_rocket * unit_cost_r)
            
            total_cost += nominal_cost
            
            # 记录
            history['year'].append(year + 2050)
            history['se'].append(eff_se / 1e6)      # 换算为百万吨
            history['rocket'].append(eff_rocket / 1e6)

        return year, total_cost / 1e9, history  # 成本换算为 Billion USD

    def _evaluate(self, x, out, *args, **kwargs):
        # NSGA-II 调用的评估函数
        year, cost, _ = self._simulate(x)
        out["F"] = [year, cost]

# ==========================================
# 2. 执行优化 (NSGA-II)
# ==========================================
problem = MoonColonyAdvanced()

algorithm = NSGA2(
    pop_size=200,                # 种群大小：200 (越大越精确)
    n_offsprings=100,            # 每次繁衍后代数
    sampling=FloatRandomSampling(),
    crossover=SBX(prob=0.9, eta=15),  # 模拟二进制交叉
    mutation=PM(eta=20),              # 多项式变异
    eliminate_duplicates=True
)

termination = get_termination("n_gen", 200) # 迭代 200 代

print("🚀 正在启动 NSGA-II 进化计算...")
res = minimize(problem, algorithm, termination, seed=42, verbose=True)
print("✅ 优化完成！")

# ==========================================
# 3. 结果分析与决策 (寻找 Knee Point)
# ==========================================
F = res.F  # 目标函数值矩阵 [时间, 成本]
X = res.X  # 决策变量矩阵

# 归一化处理，寻找距离理想点(0,0)最近的解 (Knee Point)
F_norm = (F - F.min(axis=0)) / (F.max(axis=0) - F.min(axis=0) + 1e-9)
dist_to_ideal = np.sqrt(np.sum(F_norm**2, axis=1))
best_idx = np.argmin(dist_to_ideal)

best_time = F[best_idx, 0]
best_cost = F[best_idx, 1]
best_strategy = X[best_idx]

# 获取最优方案的详细历史
_, _, best_history = problem._simulate(best_strategy)

print("\n" + "="*40)
print("🏆 MCM 推荐方案 (Best Trade-off)")
print("="*40)
print(f"预期工期: {best_time:.1f} 年")
print(f"完工年份: {2050 + int(best_time)}")
print(f"总成本  : ${best_cost:.2f} Billion USD")
print(f"火箭策略: {np.round(best_strategy, 2)}")
print("(策略含义: 项目进度在 0-20%, 20-40%... 时火箭的投入强度)")

# ==========================================
# 4. 专业级绘图
# ==========================================
fig = plt.figure(figsize=(16, 7))

# --- 图1: 帕累托前沿 ---
ax1 = fig.add_subplot(1, 2, 1)
# 绘制所有非支配解
ax1.scatter(F[:, 0], F[:, 1], s=40, facecolors='none', edgecolors='#1f77b4', alpha=0.8, label='Pareto Optimal Solutions')
# 高亮推荐点
ax1.scatter(best_time, best_cost, color='#d62728', s=150, marker='*', zorder=10, label='Recommended Strategy (Knee Point)')

# 标注极值点
min_time_idx = np.argmin(F[:, 0])
min_cost_idx = np.argmin(F[:, 1])
ax1.text(F[min_time_idx, 0], F[min_time_idx, 1], f' Fastest\n {F[min_time_idx, 0]:.0f} yrs', ha='center', va='bottom', fontsize=9)
ax1.text(F[min_cost_idx, 0], F[min_cost_idx, 1], f' Cheapest\n ${F[min_cost_idx, 1]:.0f}B', ha='left', va='center', fontsize=9)

ax1.set_title("Pareto Front: Time vs Cost Trade-off", fontsize=14, fontweight='bold')
ax1.set_xlabel("Construction Time (Years)", fontsize=12)
ax1.set_ylabel("Total Cost (Billion USD)", fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.6)
ax1.legend()

# --- 图2: 推荐方案的建设进度堆叠图 ---
ax2 = fig.add_subplot(1, 2, 2)
years = best_history['year']
se_vol = best_history['se']
rocket_vol = best_history['rocket']

ax2.stackplot(years, se_vol, rocket_vol, 
              labels=['Space Elevator (Low Cost)', 'Rockets (High Speed)'], 
              colors=['#2ca02c', '#ff7f0e'], alpha=0.8)

ax2.set_title(f"Transport Strategy Timeline (Finish: {int(years[-1])})", fontsize=14, fontweight='bold')
ax2.set_xlabel("Year", fontsize=12)
ax2.set_ylabel("Annual Material Transport (Million Tons)", fontsize=12)
ax2.legend(loc='upper right', frameon=True, fancybox=True, framealpha=0.9)
ax2.grid(True, linestyle='--', alpha=0.4)
ax2.set_xlim(years[0], years[-1])

plt.tight_layout()
plt.savefig('MCM_ProblemB_Solution.png', dpi=300)
plt.show()

print("\n图表已保存为 'MCM_ProblemB_Solution.png'")