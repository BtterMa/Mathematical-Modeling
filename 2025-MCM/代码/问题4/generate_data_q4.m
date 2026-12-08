function [wear_data, time_points, maintenance_history] = generate_data_q4()
    % 生成模拟数据用于年代推断分析
    rng(42); % 设置随机数种子确保可重复性
    
    % 时间参数设置
    years = 100; % 模拟100年
    time_points = linspace(0, years, 12*years); % 月度数据点
    
    % 基础参数
    k0 = 2e-4; % 初始磨损系数
    alpha = 0.01; % 材料衰减率
    beta = 5e-5; % 残余磨损系数
    N0 = 100; % 基础使用强度
    gamma = 0.2; % 季节性波动幅度
    omega = 2*pi; % 季节性周期
    eta = 0.001; % 长期趋势系数
    
    % 生成维修历史
    maintenance_times = [20, 45, 75]; % 维修发生的年份
    maintenance_degree = [0.3, 0.5, 0.4]; % 维修程度（恢复比例）
    maintenance_history = struct('times', maintenance_times, ...
                               'degree', maintenance_degree);
    
    % 计算磨损过程
    wear_rate = zeros(size(time_points));
    wear_data = zeros(size(time_points));
    current_wear = 0;
    
    for i = 1:length(time_points)
        t = time_points(i);
        % 材料磨损系数
        k = k0 * exp(-alpha * t) + beta;
        
        % 使用强度
        N = N0 * (1 + gamma * sin(omega * t/12)) * (1 + eta * t);
        
        % 环境影响（简化模型）
        E = 1 + 0.1 * sin(pi * t/6);
        
        % 计算磨损率
        wear_rate(i) = k * N * E;
        
        % 累积磨损
        if i > 1
            dt = time_points(i) - time_points(i-1);
            current_wear = current_wear + wear_rate(i) * dt;
        end
        
        % 考虑维修影响
        for j = 1:length(maintenance_times)
            if abs(t - maintenance_times(j)) < 1/24 % 维修发生在特定月份
                current_wear = current_wear * (1 - maintenance_degree(j));
            end
        end
        
        wear_data(i) = current_wear;
    end
    
    % 添加随机噪声
    noise = 0.05 * max(wear_data) * randn(size(wear_data));
    wear_data = wear_data + noise;
    
    % 确保所有磨损值非负
    wear_data = max(wear_data, 0);
end