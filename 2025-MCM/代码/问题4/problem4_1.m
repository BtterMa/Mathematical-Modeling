clear; clc; close all;

% 设置中文显示
set(0,'DefaultAxesFontName','SimSun');
set(0,'DefaultTextFontName','SimSun');

% 生成模拟数据
[wear_data, time_points, maintenance_history] = generate_data_q4();

% 模型参数初始化
n_iterations = 1000;
burnin = 200;
n_chains = 3;


% MCMC参数估计
[age_estimate, uncertainty, maintenance_detected] = ...
    mcmc_age_estimation(wear_data, time_points, n_iterations, burnin, n_chains);

% 可靠性分析
reliability = calculate_reliability(age_estimate, uncertainty);
credibility_index = calculate_credibility_index(age_estimate, uncertainty, wear_data);

% 结果可视化
visualize_results(wear_data, time_points, age_estimate, uncertainty, ...
                 maintenance_detected, maintenance_history);

% 保存结果
save_results(age_estimate, uncertainty, reliability, credibility_index, ...
            maintenance_detected);


% ===== 辅助函数 =====
function [age_est, uncert, maint_det] = mcmc_age_estimation(wear, time, n_iter, burnin, n_chains)
    % MCMC估计实现
    age_samples = zeros(n_chains, n_iter);
    maintenance_points = cell(n_chains, 1);
    
    for chain = 1:n_chains
        current_age = 100 * rand(); 

        for iter = 1:n_iter
            % 提出新的年龄估计
            proposed_age = current_age + randn() * 5;
            if proposed_age < 0
                continue
            end
            
            % 计算接受概率
            current_likelihood = compute_likelihood(wear, time, current_age);
            proposed_likelihood = compute_likelihood(wear, time, proposed_age);
            
            if rand() < min(1, proposed_likelihood/current_likelihood)
                current_age = proposed_age;
            end
            
            age_samples(chain, iter) = current_age;

        end
        
        % 检测维修点
        maintenance_points{chain} = detect_maintenance_points(wear, time);
    end
    
    % 合并链后的处理
    valid_samples = age_samples(:, burnin+1:end);
    age_est = mean(valid_samples(:));
    uncert = std(valid_samples(:));
    
    % 整合维修检测结果
    maint_det = combine_maintenance_detection(maintenance_points);

end

function combined_points = combine_maintenance_detection(maintenance_points)
    % 合并多个链检测到的维修点
    all_points = [];
    
    % 收集所有链检测到的点
    for i = 1:length(maintenance_points)
        all_points = [all_points; maintenance_points{i}(:)];

    end
    
    % 对检测点进行聚类
    if isempty(all_points)
        combined_points = [];
        return;
    end
    
    % 按时间排序
    all_points = sort(all_points);
    
    % 合并临近的点（距离小于12个月的点视为同一维修事件）
    threshold = 12;
    current_cluster = all_points(1);

    clusters = {};
    current_points = [all_points(1)];
    
    for i = 2:length(all_points)
        if all_points(i) - current_cluster < threshold
            current_points = [current_points; all_points(i)];

        else
            clusters{end+1} = current_points;
            current_points = [all_points(i)];
            current_cluster = all_points(i);
        end
    end
    clusters{end+1} = current_points;
    
    % 取每个簇的中位数作为最终维修点
    combined_points = zeros(1, length(clusters));
    for i = 1:length(clusters)
        combined_points(i) = median(clusters{i});
    end
end

function likelihood = compute_likelihood(wear, time, age)

    % 计算似然函数
    predicted_wear = simulate_wear_process(time, age);
    residuals = wear - predicted_wear;
    likelihood = exp(-sum(residuals.^2));
end

function wear = simulate_wear_process(time, age)
    % 模拟磨损过程
    k0 = 2e-4;
    wear = k0 * time .* exp(-time/age);
end

function points = detect_maintenance_points(wear, time)

    % 检测维修点
    gradient = diff(wear)./diff(time);
    threshold = -2 * std(gradient);
    points = find(gradient < threshold) + 1;
end

function r = calculate_reliability(age_est, uncert)
    % 计算可靠性指标
    r = 1 - uncert./age_est;
end

function ci = calculate_credibility_index(age_est, uncert, wear)
    % 计算可信度指数
    stability = std(diff(wear))/mean(wear);
    ci = (1 - uncert/age_est) .* exp(-stability);
end

function visualize_results(wear, time, age_est, uncert, maint_det, maint_hist)
    % 磨损曲线
    figure('Position', [100 100 800 500]);
    plot(time, wear, 'b-', 'LineWidth', 1.5);

    hold on;
    
    % 标注维修点
    for i = 1:length(maint_det)
        xline(time(floor(maint_det(i))), 'r--', '检测到的维修点');

    end
    
    % 标注真实维修点
    for i = 1:length(maint_hist.times)
        xline(maint_hist.times(i), 'g--', '真实维修点');
    end
    
    title('楼梯磨损随时间变化曲线');
    xlabel('时间 (年)');
    ylabel('磨损深度 (mm)');
    grid on;
%     legend('磨损数据', '检测维修点', '真实维修点');
    saveas(gcf, '问题4_磨损时间曲线.png');
    print('问题4_磨损时间曲线_高清', '-dpng', '-r300');
    
    % 年代估计不确定性
    figure('Position', [100 100 800 500]);
    errorbar(age_est, mean(wear), uncert, 'bo', 'MarkerSize', 10);

    title('年代估计及不确定性');
    xlabel('估计年代 (年)');
    ylabel('平均磨损深度 (mm)');
    grid on;
    saveas(gcf, '问题4_年代估计.png');
    print('问题4_年代估计_高清', '-dpng', '-r300');
end


function save_results(age_est, uncert, reliability, cred_index, maint_det)
    % 创建结果表格
    results = table(age_est, uncert, reliability, cred_index, ...
                   'VariableNames', {'估计年代', '不确定性', '可靠性指标', '可信度指数'});
    
    % 保存维修历史
    maintenance = table(maint_det', 'VariableNames', {'检测到的维修时间点'});
    
    % 写入Excel文件
    writetable(results, '问题4_年代推断结果.xlsx', 'Sheet', 1);
    writetable(maintenance, '问题4_年代推断结果.xlsx', 'Sheet', 2);

end