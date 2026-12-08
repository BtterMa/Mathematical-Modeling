function [material_data, historical_records, usage_data] = generate_data_q5()
    % 设置随机数种子确保可重复性
    rng(42);
    
    % 生成材料特征数据
    n_samples = 100;
    n_features = 5;
    material_data = struct();
    % 化学成分特征（模拟5种主要元素的含量）
    material_data.chemical = rand(n_samples, n_features);
    % 物理特性（密度、强度、弹性模量等）
    material_data.physical = struct('density', 2.5 + 0.2*randn(n_samples,1), ...
                                  'strength', 50 + 5*randn(n_samples,1), ...
                                  'elasticity', 30 + 3*randn(n_samples,1));
    
    % 生成历史记录数据
    n_records = 50;
    historical_records = struct();
    % 时间点（年份）
    historical_records.years = sort(1800 + 200*rand(n_records,1));
    % 记录类型（1-维修，2-改造，3-使用记录）
    historical_records.types = randi(3, n_records, 1);
    % 记录可信度
    historical_records.reliability = 0.5 + 0.5*rand(n_records,1);
    % 记录内容（简化为数值描述）
    historical_records.content = randn(n_records,1);
    
    % 生成使用数据
    years = 1800:2024;
    n_years = length(years);
    usage_data = struct();
    usage_data.years = years';
    
    % 模拟使用强度随时间的变化
    base_intensity = exp((years-1800)/100) ./ (1 + exp((years-1900)/50));
    seasonal = 0.2 * sin(2*pi*(1:n_years)/12);
    trend = 0.001 * (years-1800);
    usage_data.intensity = base_intensity + seasonal + trend + 0.1*randn(1,n_years);
    
    % 添加特殊事件
    events = [1850, 1900, 1950, 2000]; % 重要历史事件年份
    for evt = events
        idx = years == evt;
        usage_data.intensity(idx) = usage_data.intensity(idx) * 1.5;
    end
    
    % 确保所有数据非负
    usage_data.intensity = max(usage_data.intensity, 0);
end