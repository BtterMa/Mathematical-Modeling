function MCM_ProblemB_LCA_Pareto()
    % =========================================================================
    % 2026 MCM Problem B: 针对第四问的多目标帕累托优化 (LCA增强版)
    % 核心思路: 成本(Cost) vs 时间(Time) vs 环境(Env) 的三维权衡
    % =========================================================================
    
    clc; clear; close all;
    rng('shuffle'); % 设置随机种子

    disp('正在初始化 LCA 参数模型...');
    LCA = init_lca_model();

    % =====================================================================
    % 1. 蒙特卡洛多目标模拟
    % =====================================================================
    num_simulations = 1000;
    results = zeros(num_simulations, 6); % [Cost, Time, Env, w_c, w_t, w_e]
    strategies = cell(num_simulations, 1); % 存储每个方案的详细轨迹

    disp(['开始进行 ', num2str(num_simulations), ' 次多目标进化模拟...']);
    
    tic; % 计时开始
    for i = 1:num_simulations
        % 生成随机权重 (Dirichlet分布: 随机生成三个数并归一化，和为1)
        r = rand(1, 3);
        weights = r / sum(r); % [w_cost, w_time, w_env]
        
        % 运行单次仿真
        [cost, time, env, traj_log] = simulate_mission(weights, LCA);
        
        % 记录结果
        results(i, :) = [cost, time, env, weights];
        strategies{i} = traj_log;
        
        if mod(i, 100) == 0
            fprintf('已完成: %d / %d\n', i, num_simulations);
        end
    end
    toc;

    % =====================================================================
    % 2. 帕累托前沿筛选 (Pareto Filter)
    % =====================================================================
    disp('正在筛选帕累托最优解...');
    objectives = results(:, 1:3); % 只取 Cost, Time, Env
    is_pareto = false(num_simulations, 1);

    for i = 1:num_simulations
        % 假设点 i 是帕累托最优，除非找到比它更好的点
        dominated = false;
        for j = 1:num_simulations
            if i == j
                continue;
            end
            % 如果 j 在所有维度都比 i 好或相等，且至少有一个维度更好
            if all(objectives(j,:) <= objectives(i,:)) && any(objectives(j,:) < objectives(i,:))
                dominated = true;
                break;
            end
        end
        if ~dominated
            is_pareto(i) = true;
        end
    end
    
    pareto_indices = find(is_pareto);
    pareto_data = results(pareto_indices, :);
    fprintf('模拟完成。找到 %d 个帕累托最优解。\n', length(pareto_indices));

    % =====================================================================
    % 3. 可视化结果
    % =====================================================================
    plot_results(results, pareto_data, strategies, pareto_indices, results);

end

%% ========================================================================
%  局部函数定义区
% =========================================================================

function LCA = init_lca_model()
    % 初始化生命周期评估(LCA)参数
    % 数据来源: ESA LCA Guidelines / SpaceX Starship Data
    
    LCA.FUEL_TO_PAYLOAD_RATIO = 28.0;  % 燃料/载荷比 (每运1吨货消耗28吨推进剂)
    LCA.METHANE_MASS_RATIO = 0.22;     % 甲烷占推进剂质量比例 (O/F ~ 3.6)
    
    % GWP (Global Warming Potential)
    % 1kg 甲烷燃烧 -> 2.75kg CO2 + 2.25kg H2O, 加上泄露因子，设为 3.5
    LCA.GWP_FACTOR_FUEL = 3.5;         
    
    % ODP (Ozone Depletion) & Stratospheric Forcing
    % 平流层破坏惩罚基数 (非线性增长)
    LCA.STRATO_PENALTY_BASE = 500.0;   
    
    % 电梯端 (Space Elevator)
    % 建设阶段的巨额环境债 (ADP + Manufacturing Carbon)
    LCA.SE_CONSTRUCTION_DEBT = 5.0e7;  % 单位: kg CO2e
    LCA.SE_ANNUAL_MAINTENANCE = 0.01;  % 每年维护产生的排放比例
    
    % 电力清洁度 (随时间指数衰减)
    LCA.GRID_EMISSION_INIT = 0.4;      % kgCO2/kWh
    LCA.GRID_DECAY_RATE = 0.03;
end

function [cap_rocket, cost_rocket, cap_se, cost_se] = get_capacity_curves(t)
    % 获取第 t 年的运力和成本参数
    
    % 火箭: 技术成熟，单次载荷微增，成本下降
    cap_rocket = 150.0 * (1 + 0.001 * t); 
    cost_rocket = 15.0 * exp(-0.02 * t); % 单位成本下降 (M$)
    
    % 电梯: S形建设曲线
    % t=0 (2050年) 只有少量运力，t=30 (2080年) 达到主要运力
    progress = 1.0 / (1 + exp(-0.15 * (t - 25)));
    cap_se = 179000.0 * progress;
    cost_se = 500.0 * exp(-0.05 * t) + 10.0; % 初期极贵，后期极便宜
end

function cost = get_rocket_env_cost(launches, payload, t, LCA)
    % 计算火箭的年度环境成本 J_env_rocket
    if launches <= 0
        cost = 0;
        return;
    end
    
    % 1. 燃料碳排放 (GWP)
    total_fuel = launches * payload * LCA.FUEL_TO_PAYLOAD_RATIO;
    gwp_cost = total_fuel * LCA.METHANE_MASS_RATIO * LCA.GWP_FACTOR_FUEL;
    
    % 2. 平流层破坏惩罚 (ODP + Soot) - 关键的非线性项
    % 发射越密集，对臭氧层破坏越大 (平方级或1.2次方级增长)
    strato_cost = LCA.STRATO_PENALTY_BASE * (launches ^ 1.2);
    
    % 3. 技术进步因子 (每10年减排约 5%)
    tech_factor = exp(-0.005 * t);
    
    cost = (gwp_cost + strato_cost) * tech_factor;
end

function cost = get_elevator_env_cost(mass, t, LCA)
    % 计算电梯的年度环境成本 J_env_se
    
    % 1. 运行电力排放 (假设每kg货物消耗 100kWh)
    energy_per_kg = 100.0; 
    grid_factor = LCA.GRID_EMISSION_INIT * exp(-LCA.GRID_DECAY_RATE * t);
    op_emission = mass * energy_per_kg * grid_factor;
    
    % 2. 设施维护排放 (基于建设债的固定比例)
    maint_emission = LCA.SE_CONSTRUCTION_DEBT * LCA.SE_ANNUAL_MAINTENANCE;
    
    cost = op_emission + maint_emission;
end

function [cum_cost, t, cum_env, log_struct] = simulate_mission(weights, LCA)
    % 仿真引擎：根据给定权重进行逐年决策
    w_c = weights(1);
    w_t = weights(2);
    w_e = weights(3);
    
    total_mass_needed = 1e8; % 1亿吨
    current_mass = 0;
    t = 0; % 第0年 = 2050
    
    cum_cost = 0;
    cum_env = LCA.SE_CONSTRUCTION_DEBT; % 初始背负建设环境债
    
    max_years = 300;
    
    % 记录轨迹
    log_t = [];
    log_rockets = [];
    
    while current_mass < total_mass_needed && t < max_years
        [cap_r_unit, cost_r_unit, cap_se_total, cost_se_unit] = get_capacity_curves(t);
        
        % 决策变量：当年发多少枚火箭？(离散选择以加速计算)
        possible_launches = [0, 500, 1500, 3000];
        
        best_score = inf;
        best_p = 0;
        best_metrics = [0, 0, 0]; % cost, mass, env
        
        for p = possible_launches
            % 1. 计算产出 (Mass)
            mass_r = p * cap_r_unit;
            mass_se = cap_se_total; % 电梯总是满负荷运(边际成本低)
            total_mass_year = mass_r + mass_se;
            
            % 2. 计算成本 (Cost) - 归一化因子 1e5
            cost_year = (mass_r * cost_r_unit) + (mass_se * cost_se_unit);
            norm_cost = cost_year / 1e5;
            
            % 3. 计算环境 (Env) - 归一化因子 1e6
            env_r = get_rocket_env_cost(p, cap_r_unit, t, LCA);
            env_se = get_elevator_env_cost(mass_se, t, LCA);
            env_year = env_r + env_se;
            norm_env = env_year / 1e6;
            
            % 4. 计算时间收益 (Time)
            % 运得越多，剩余时间越短 -> 速度倒数
            speed_score = 1.0 / (total_mass_year + 1e-6) * 1e7;
            
            % 综合评分 (越小越好)
            score = w_c * norm_cost + w_e * norm_env + w_t * speed_score;
            
            if score < best_score
                best_score = score;
                best_p = p;
                best_metrics = [cost_year, total_mass_year, env_year];
            end
        end
        
        % 执行最佳策略
        current_mass = current_mass + best_metrics(2);
        cum_cost = cum_cost + best_metrics(1);
        cum_env = cum_env + best_metrics(3);
        
        log_t(end+1) = t;
        log_rockets(end+1) = best_p;
        
        t = t + 1;
    end
    
    log_struct.t = log_t;
    log_struct.rockets = log_rockets;
end

function plot_results(all_results, pareto_data, strategies, pareto_indices, ~)
    % 创建图形窗口
    figure('Name', 'LCA Multi-Objective Optimization', 'Color', 'w', 'Position', [100, 100, 1200, 600]);
    
    % --- 图1: 3D 帕累托前沿 ---
    subplot(1, 2, 1);
    % 绘制所有点(灰色背景)
    scatter3(all_results(:,1), all_results(:,2), all_results(:,3), 10, [0.8 0.8 0.8], 'filled');
    hold on;
    % 绘制帕累托点
    scatter3(pareto_data(:,1), pareto_data(:,2), pareto_data(:,3), 50, pareto_data(:,3), 'filled', 'MarkerEdgeColor', 'k');
    
    xlabel('Total Cost (M$)');
    ylabel('Time (Years)');
    zlabel('Env Impact (Ton CO2e)');
    title('3D Pareto Frontier: Cost-Time-Environment');
    grid on;
    view(45, 30);
    cb = colorbar;
    cb.Label.String = 'Environmental Impact';
    colormap(gca, 'parula');
    
    % --- 图2: 策略对比 (最快 vs 最环保) ---
    subplot(1, 2, 2);
    
    % 找到 Time 最小的索引 (在所有结果中)
    [~, idx_fastest] = min(all_results(:,2));
    % 找到 Env 最小的索引
    [~, idx_greenest] = min(all_results(:,3));
    
    strat_fast = strategies{idx_fastest};
    strat_green = strategies{idx_greenest};
    
    plot(strat_fast.t, strat_fast.rockets, 'r--', 'LineWidth', 1.5);
    hold on;
    plot(strat_green.t, strat_green.rockets, 'g-', 'LineWidth', 2);
    
    xlabel('Mission Year (t)');
    ylabel('Rocket Launches per Year');
    title('Strategy Comparison: Aggressive(Red) vs Eco-Friendly(Green)');
    legend('Fastest Strategy', 'Greenest Strategy');
    grid on;
    
    % --- 额外输出: 绘制2D投影 (时间 vs 环境) ---
    figure('Name', 'Trade-off: Speed vs Sustainability', 'Color', 'w');
    scatter(all_results(:,2), all_results(:,3), 20, [0.6 0.6 0.6], 'filled');
    hold on;
    scatter(pareto_data(:,2), pareto_data(:,3), 50, 'r', 'filled');
    xlabel('Completion Time (Years)');
    ylabel('Total Env Impact (Ton CO2e)');
    title('Trade-off: Speed vs Sustainability');
    legend('Dominated Solutions', 'Pareto Optimal');
    grid on;
end