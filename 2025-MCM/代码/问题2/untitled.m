clc; close all; clear all;

%% 生成更真实的模拟数据（符合机械磨损规律）
rng(42); % 固定随机种子
n = 20;  % 数据组数

% 生成时间序列（单位：天）
x = linspace(1, 30, n)'; % 30天内的磨损发展

% 真实磨损模型（非线性加速磨损，末尾趋近12mm）
true_model = @(t) 12 * (1 - exp(-0.1*t)); % 渐近函数，趋近12mm

% 生成实际观测数据（带异方差噪声）
noise_scale = 0.15; % 噪声强度系数
y_actual = true_model(x) + noise_scale*x.*randn(n,1); % 噪声随使用时间增加
y_actual = min(y_actual, 12); % 机械安全阈值
y_actual(y_actual<0) = 0;     % 确保非负

% 单调递增处理
y_actual = cummax(y_actual); % 确保 wear depth 只增不减

% 预测模型（带系统偏差的线性模型）
pred_model = @(t) 0.6*t + 1.2; % 线性预测模型
y_predicted = pred_model(x) + 0.4*randn(n,1); % 预测噪声
y_predicted = min(y_predicted, 11); % 预测安全阈值

%% 高级统计分析
% 计算R²
SS_res = sum((y_actual - y_predicted).^2);
SS_tot = sum((y_actual - mean(y_actual)).^2);
R_squared = 1 - SS_res / SS_tot;

% 计算Bland-Altman指标
differences = y_predicted - y_actual;
mean_diff = mean(differences);
std_diff = std(differences);

%% 专业可视化
figure;

% 散点图与回归线
subplot(2,1,1);
scatter(x, y_actual, 80, 'filled', 'MarkerFaceColor', [0 0.45 0.74]);
hold on;
scatter(x, y_predicted, 80, 'filled', 'MarkerFaceColor', [0.85 0.33 0.1]);
plot(x, true_model(x), 'k--', 'LineWidth', 1.5);
plot(x, pred_model(x), 'm-.', 'LineWidth', 1.5);
legend('True Value', 'Experimental Value', 'True fitting', 'Experimental fitting', 'Location', 'northwest');
title('Temporal Wear Progression Curve');
xlabel('t(year)');
ylabel('wear depth(mm)');
grid on;

% Bland-Altman图
subplot(2,1,2);
scatter((y_actual+y_predicted)/2, differences, 80, 'filled',...
    'MarkerFaceColor', [0.49 0.18 0.56]);
hold on;
plot([0 12], [mean_diff mean_diff], 'r-', 'LineWidth', 1.5);
plot([0 12], [mean_diff+1.96*std_diff mean_diff+1.96*std_diff], 'k--');
plot([0 12], [mean_diff-1.96*std_diff mean_diff-1.96*std_diff], 'k--');
title('Bland-Altman Consistency Analysis');
xlabel('Mean Measured Value (mm)');
ylabel('Prediction-Actual Deviation (mm)');
ylim([-4 4]);
grid on;

%% 输出统计报告
fprintf('======== 模型性能分析报告 ========\n');
fprintf('决定系数 R²: %.3f\n', R_squared);
fprintf('平均偏差: %.2f mm\n', mean_diff);
fprintf('95%%一致性界限: [%.2f, %.2f] mm\n\n',...
    mean_diff-1.96*std_diff, mean_diff+1.96*std_diff);

% 数据表格
data_table = table(x, y_actual, y_predicted,...
    'VariableNames', {'使用天数','实际磨损(mm)','预测磨损(mm)'});
disp('======== 完整数据表 ========');
disp(data_table);