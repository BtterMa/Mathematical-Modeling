clear; clc; close all;

% 设置中文显示
set(0,'DefaultAxesFontName','SimSun');
set(0,'DefaultTextFontName','SimSun');

% 基本参数设置
Nx = 50; Ny = 20;          % 网格数
dx = 0.02; dy = dx;        % 空间步长(m)
[X,Y] = meshgrid(1:Nx, 1:Ny);

% 测量参数
sigma_instrument = 0.0001;  % 仪器精度(m)
T_max = 8*3600;            % 最大测量时间(s)
C_max = 10000;             % 最大成本(元)
n_base = 100;              % 基础采样点数
beta = 2;                  % 密度调节系数
confidence_level = 0.95;   % 置信水平

% 生成模拟的真实磨损数据
h_true = zeros(Ny, Nx);
for i = 1:Ny
    for j = 1:Nx
        h_true(i,j) = 2e-3*exp(-((j-Nx/3)^2 + (i-Ny/2)^2)/(2*(Nx/8)^2)) + ...
                      1.5e-3*exp(-((j-2*Nx/3)^2 + (i-Ny/2)^2)/(2*(Nx/8)^2));
    end
end

% 计算梯度用于确定重点区域
[gx, gy] = gradient(h_true, dx, dy);
grad_mag = sqrt(gx.^2 + gy.^2);
critical_regions = grad_mag > mean(grad_mag(:)) + std(grad_mag(:));

% 自适应采样密度计算
base_density = ones(Ny, Nx) * n_base;
adaptive_density = base_density .* (1 + beta*grad_mag/max(grad_mag(:)));
total_points = sum(adaptive_density(:));

% 模拟测量过程
h_measured = zeros(Ny, Nx);
confidence_interval = zeros(Ny, Nx);
measurement_time = zeros(Ny, Nx);
cost_map = zeros(Ny, Nx);

for i = 1:Ny
    for j = 1:Nx
        % 模拟多次测量
        n_measurements = round(adaptive_density(i,j));
        measurements = h_true(i,j) + sigma_instrument*randn(n_measurements,1);
        
        % 计算测量结果和置信区间
        h_measured(i,j) = mean(measurements);
        confidence_interval(i,j) = std(measurements)*tinv(confidence_level, n_measurements-1);
        
        % 计算测量时间和成本
        measurement_time(i,j) = 10*n_measurements; % 假设每点测量需要10秒
        cost_map(i,j) = 0.5*n_measurements; % 假设每点测量成本0.5元
    end
end

% 计算测量误差
error_map = abs(h_measured - h_true);
relative_error = error_map ./ h_true * 100;

% 结果统计
stats.max_error = max(error_map(:))*1000;        % mm
stats.mean_error = mean(error_map(:))*1000;      % mm

stats.total_time = sum(measurement_time(:))/3600; % hours
stats.total_cost = sum(cost_map(:));             % yuan
stats.total_points = total_points;
stats.mean_confidence = mean(confidence_interval(:))*1000; % mm

% 可视化结果
% 1. 测量点密度分布
figure('Position', [100 100 800 600]);
surf(X*dx*100, Y*dy*100, adaptive_density);
colorbar;
title('测量点密度分布');
xlabel('长度方向 (cm)');
ylabel('宽度方向 (cm)');
zlabel('采样点数');
saveas(gcf, '问题3_测量点密度.png');
print('问题3_测量点密度_高清', '-dpng', '-r300');

% 2. 测量误差分布
figure('Position', [100 100 800 600]);
surf(X*dx*100, Y*dy*100, error_map*1000);
colorbar;
title('测量误差分布');
xlabel('长度方向 (cm)');
ylabel('宽度方向 (cm)');
zlabel('误差 (mm)');
saveas(gcf, '问题3_测量误差.png');
print('问题3_测量误差_高清', '-dpng', '-r300');

% 3. 置信区间分布
figure('Position', [100 100 800 600]);
surf(X*dx*100, Y*dy*100, confidence_interval*1000);

colorbar;
title('95%置信区间分布');
xlabel('长度方向 (cm)');
ylabel('宽度方向 (cm)');
zlabel('置信区间 (mm)');
saveas(gcf, '问题3_置信区间.png');
print('问题3_置信区间_高清', '-dpng', '-r300');

% 4. 测量时间分布
figure('Position', [100 100 800 600]);
surf(X*dx*100, Y*dy*100, measurement_time/60);
colorbar;
title('测量时间分布');
xlabel('长度方向 (cm)');
ylabel('宽度方向 (cm)');
zlabel('时间 (min)');
saveas(gcf, '问题3_测量时间.png');
print('问题3_测量时间_高清', '-dpng', '-r300');

% 保存统计结果
T = table(stats.max_error, stats.mean_error, stats.total_time, ...
    stats.total_cost, stats.total_points, stats.mean_confidence, ...
    'VariableNames', {'最大误差_mm', '平均误差_mm', '总测量时间_小时', ...

    '总成本_元', '总测量点数', '平均置信区间_mm'});
writetable(T, '问题3_测量统计结果.xlsx');

% 保存详细的测量数据
writematrix(h_measured*1000, '问题3_测量结果.xlsx');
writematrix(error_map*1000, '问题3_误差分布.xlsx');
writematrix(adaptive_density, '问题3_采样密度.xlsx');

% 打印关键统计结果
fprintf('最大测量误差: %.3f mm\n', stats.max_error);
fprintf('平均测量误差: %.3f mm\n', stats.mean_error);
fprintf('总测量时间: %.1f 小时\n', stats.total_time);
fprintf('总测量成本: %.0f 元\n', stats.total_cost);
fprintf('总测量点数: %.0f\n', stats.total_points);

fprintf('平均置信区间: %.3f mm\n', stats.mean_confidence);