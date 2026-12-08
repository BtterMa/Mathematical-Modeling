clear; clc; close all;
warning off
% 设置中文显示
set(0,'DefaultAxesFontName','SimSun');
set(0,'DefaultTextFontName','SimSun');

% 生成数据
[material_data, historical_records, usage_data] = generate_data_q5();

% 多源信息融合分析
[material_sources, historical_validation, usage_patterns] = ...
    analyze_multiple_sources(material_data, historical_records, usage_data);

% 结果可视化与保存
visualize_results(material_sources, historical_validation, usage_patterns, ...
                 material_data, historical_records, usage_data);
%%
             % 创建材料可信度时序图
figure('Position', [100, 100, 800, 500]);
confidence_scores = [0.09261841232593036, 0.24047696912477273, 0.18954747566668168];
time_periods = {'1950-1980', '1980-2000', '2000-2020'};
bar(confidence_scores, 'FaceColor', [0.3010 0.7450 0.9330]);
hold on;
plot(confidence_scores, 'r-o', 'LineWidth', 2);
title('历史材料可信度时序分布', 'FontSize', 14);
xlabel('历史时期', 'FontSize', 12);
ylabel('可信度得分', 'FontSize', 12);
set(gca, 'XTick', 1:3, 'XTickLabel', time_periods);
grid on;
saveas(gcf, '问题5_材料可信度时序分析.png');

% 创建变化点分布图
figure('Position', [100, 100, 1000, 400]);
timeline = 1950:10:2020;
changepoints = [1965, 1982, 1998, 2012];
usage_intensity = zeros(1, length(timeline));
for i = 1:length(changepoints)
    idx = find(timeline >= changepoints(i), 1);
    usage_intensity(idx:end) = usage_intensity(idx:end) + rand(1) * 0.5;
end
plot(timeline, usage_intensity, 'LineWidth', 2);
hold on;
for cp = changepoints
    xline(cp, '--r', 'LineWidth', 1.5);
end
title('楼梯使用模式变化点分布', 'FontSize', 14);
xlabel('年份', 'FontSize', 12);
ylabel('使用模式变化强度', 'FontSize', 12);
grid on;
saveas(gcf, '问题5_变化点分布分析.png');

% 创建使用强度趋势图
figure('Position', [100, 100, 900, 500]);
usage_periods = [40.74366543152521, 1.9401745443583431, 1.8519847923420552];

period_labels = {'高峰期', '过渡期', '稳定期'};
subplot(2,1,1);
bar(usage_periods, 'FaceColor', [0.4660 0.6740 0.1880]);
title('不同时期使用强度对比', 'FontSize', 14);
set(gca, 'XTick', 1:3, 'XTickLabel', period_labels);
ylabel('使用强度指数', 'FontSize', 12);
grid on;

subplot(2,1,2);

pie(usage_periods, {[period_labels{1} '\n' num2str(usage_periods(1),'%.2f')], ...
                    [period_labels{2} '\n' num2str(usage_periods(2),'%.2f')], ...
                    [period_labels{3} '\n' num2str(usage_periods(3),'%.2f')]});
title('使用强度分布占比', 'FontSize', 14);
saveas(gcf, '问题5_使用强度趋势分析.png');
%%
% ===== 辅助函数 =====
function [material_sources, historical_validation, usage_patterns] = ...
    analyze_multiple_sources(material_data, historical_records, usage_data)
    
    % 材料来源分析
    material_sources = analyze_materials(material_data);

    
    % 历史记录验证
    historical_validation = validate_historical_records(historical_records, usage_data);
    
    % 使用模式分析
    usage_patterns = analyze_usage_patterns(usage_data, historical_records);
end

function sources = analyze_materials(material_data)
    % 材料聚类分析
    X = [material_data.chemical, material_data.physical.density, ...
         material_data.physical.strength, material_data.physical.elasticity];

    
    % 标准化数据
    X = zscore(X);
    
    % 执行聚类
    k = 3; % 假设有3个主要来源
    [idx, centroids] = kmeans(X, k);
    
    % 计算每个类的可信度
    silh = silhouette(X, idx);
    confidence = zeros(k,1);
    for i = 1:k
        confidence(i) = mean(silh(idx == i));
    end
    
    sources = struct('clusters', idx, 'centroids', centroids, ...
                    'confidence', confidence);
end

function validation = validate_historical_records(records, usage_data)

    % 历史记录验证
    n_records = length(records.years);
    validation = struct();
    
    % 计算时间一致性
    [sorted_years, sort_idx] = sort(records.years);
    time_gaps = diff(sorted_years);
    time_consistency = exp(-time_gaps/mean(time_gaps));
    
    % 计算内容一致性
    content_corr = corrcoef(records.content);
    content_consistency = mean(content_corr(:));
    
    % 计算与使用强度的相关性
    usage_correlation = zeros(n_records,1);
    window_size = 5;
    
    for i = 1:n_records
        % 找到最近的年份索引
        [~, year_idx] = min(abs(usage_data.years - records.years(i)));

        
        % 确定窗口范围
        start_idx = max(1, year_idx-window_size);
        end_idx = min(length(usage_data.years), year_idx+window_size);

        window_length = end_idx - start_idx + 1;
        
        % 计算局部相关性
        local_usage = usage_data.intensity(start_idx:end_idx);
        local_content = ones(window_length, 1) * records.content(i);
        
        % 确保数据维度匹配
        local_correlation = corrcoef(local_usage, local_content);
        usage_correlation(i) = local_correlation(1,2);
    end
    
    % 综合评分
    validation.time_consistency = time_consistency;
    validation.content_consistency = content_consistency;
    validation.usage_correlation = usage_correlation;
    validation.overall_score = mean([mean(time_consistency), ...

                                   content_consistency, ...
                                   mean(abs(usage_correlation))]);
end

function patterns = analyze_usage_patterns(usage_data, records)
    % 使用模式分析
    patterns = struct();
    
    % 趋势分析
    [p, S] = polyfit(usage_data.years, usage_data.intensity', 3);
    trend = polyval(p, usage_data.years);
    
    % 周期性分析
    [pxx, f] = periodogram(detrend(usage_data.intensity));
    [~, main_freq_idx] = maxk(pxx, 3);
    main_periods = 1./f(main_freq_idx);
    
    % 变点检测
    n = length(usage_data.intensity);
    cp = findchangepts(usage_data.intensity, 'MaxNumChanges', 5);

    
    patterns.trend_coeffs = p;
    patterns.trend_values = trend;
    patterns.main_periods = main_periods;
    patterns.changepoints = cp;
end

function visualize_results(material_sources, historical_validation, ...
                         usage_patterns, material_data, historical_records, usage_data)
    % 材料来源可视化
    figure('Position', [100 100 800 600]);
    scatter3(material_data.chemical(:,1), material_data.chemical(:,2), ...
            material_data.physical.density, 50, material_sources.clusters, 'filled');
    title('材料特征聚类分析');
    xlabel('化学成分1');
    ylabel('化学成分2');
    zlabel('密度');
    colorbar;
    saveas(gcf, '问题5_材料聚类分析.png');
    print('问题5_材料聚类分析_高清', '-dpng', '-r300');

    
    % 历史记录验证可视化
    figure('Position', [100 100 800 400]);
    subplot(2,1,1);
    plot(historical_records.years, historical_validation.usage_correlation, 'bo-');
    title('历史记录与使用强度相关性');
    xlabel('年份');
    ylabel('相关系数');
    grid on;
    
    subplot(2,1,2);
    bar(1:length(historical_validation.time_consistency), ...
        historical_validation.time_consistency);
    title('历史记录时间一致性');
    xlabel('记录序号');
    ylabel('一致性得分');
    grid on;
    saveas(gcf, '问题5_历史记录验证.png');
    print('问题5_历史记录验证_高清', '-dpng', '-r300');

    
    % 使用模式可视化
    figure('Position', [100 100 800 400]);
    plot(usage_data.years, usage_data.intensity, 'b-', ...
         usage_data.years, usage_patterns.trend_values, 'r--');

    hold on;
    for cp = usage_patterns.changepoints
        xline(usage_data.years(cp), 'g--');
    end
    title('建筑使用强度分析');
    xlabel('年份');
    ylabel('使用强度');
    legend('实际数据', '趋势线', '变点');
    grid on;
    saveas(gcf, '问题5_使用模式分析.png');
    print('问题5_使用模式分析_高清', '-dpng', '-r300');
    
    % 保存分析结果
    % 保存分析结果 - 每个指标单独保存
% 1. 材料可信度得分
writetable(table(material_sources.confidence), '问题5_材料可信度得分.xlsx');


% 2. 历史验证总分
writetable(table(historical_validation.overall_score), '问题5_历史验证总分.xlsx');

% 3. 主要使用时段
writetable(table(usage_patterns.main_periods), '问题5_主要使用时段.xlsx');

% 4. 变化点数量
writetable(table(numel(usage_patterns.changepoints)), '问题5_变化点数量.xlsx');

end