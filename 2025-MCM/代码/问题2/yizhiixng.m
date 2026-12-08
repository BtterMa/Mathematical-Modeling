%% 模型模拟与分析
% 作者: [你的名字]
% 日期: 2025-01-26
% 描述: 模拟台阶磨损程度与使用年限、使用频率、使用人群特征和使用强度的关系

clear; close all; clc;

%% 模拟数据生成

% 生成随机数据
n = 100; % 数据量
A = randi([10, 100], n, 1); % 使用年限（10-100年）
F = randi([36500, 365000], n, 1); % 使用频率（100-1000次/年）
C = randi([0, 2], n, 1); % 使用人群特征（0:儿童; 1:成人; 2:老年人）
S = randi([1, 5], n, 1); % 使用强度（1-5人/平方米）

% 模拟实际磨损程度（以建立模型）
% 真实模型：W = 0.1*A + 0.002*F + 0.5*C + 0.2*S + 噪声
noise = randn(n, 1) * 0.5; % 噪声（标准差0.5）
W_true = 0.1 .* A + 0.002 .* F + 0.5 .* C + 0.2 .* S + noise;

%% 模型训练与评估

% 使用多项式回归模型进行拟合
X = [A, F, C, S];
% 拟合模型 W = α*A + β*F + γ*C + δ*S
model = fitlm(X, W_true, 'linear');

% 显示模型参数
disp('训练得到的模型参数：');
disp(['α = ', num2str(model.Coefficients.Estimate(2))]);
disp(['β = ', num2str(model.Coefficients.Estimate(3))]);
disp(['γ = ', num2str(model.Coefficients.Estimate(4))]);
disp(['δ = ', num2str(model.Coefficients.Estimate(5))]);

%% 模型验证

% 预测磨损程度
W_pred = model.predict(X);

% 计算误差
error = W_true - W_pred;
mse = mean(error .^ 2);
rmse = sqrt(mse);

% 显示误差指标
disp(['平均误差 (MSE) = ', num2str(mse)]);
disp(['均方根误差 (RMSE) = ', num2str(rmse)]);


%% 数据可视化

% 绘制实际磨损程度与预测磨损程度的散点图
figure;
scatter(W_true, W_pred, 'filled');
xlabel('实际磨损程度');
ylabel('预测磨损程度');
title('实际磨损程度与预测磨损程度的比较');
grid on;

% 添加对角线 y = x
hold on;
plot([min(W_true), max(W_true)], [min(W_true), max(W_true)], 'r', 'LineWidth', 2);

%% 结果分析

% 分析模型的可靠性
if rmse < 0.5
    disp('模型具有较高的可靠性。');
else
    disp('模型的可靠性较低，需要进一步优化。');
end


%% 数据导出

% 可以导出数据用于进一步分析或报告
data = table(A, F, C, S, W_true, W_pred, error);
writetable(data, 'stair_wear_data.csv', 'Delimiter', ',');
disp('数据已导出到 stair_wear_data.csv 文件中。');