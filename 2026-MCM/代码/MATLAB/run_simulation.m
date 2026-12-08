% run_simulation.m (精进版)
clear; clc; close all;

% 1. 获取参数
disp('Step 1: Fitting Parameters...');
try
    water_per_cap = get_water_parameters(false); % 设为 false 不弹拟合图
catch
    warning('Using default water parameter.');
    water_per_cap = 541.87;
end

% 2. 初始化模型
disp('Step 2: Initializing Q3 Model (Enhanced)...');
model = Q3(593, 21464577.32, water_per_cap);

% 3. 运行仿真
disp('Step 3: Running Simulation (2050-2100)...');
results = model.run_simulation(2050, 2100);

% 4. 高级可视化 (对应 Q3_plot.py)
figure('Name', 'Simulation Results Enhanced', 'Color', 'w', 'Position', [100, 100, 1200, 800]);

% --- 图1: 动态库存平衡 (Dynamic Inventory Balance) ---
subplot(2, 2, [1, 2]);
yyaxis left
% 绘制需求
plot(results.Year, results.Demand / 1e6, 'b--', 'LineWidth', 1.5); hold on;
% 绘制 Supply (近似)
supply_est = [0; diff(results.Ws)] + results.Demand;
x_fill = [results.Year; flipud(results.Year)];
y_fill = [results.Demand/1e6; flipud(supply_est/1e6)];
% 填充 Supply surplus 区域 (模仿 Python fill_between)
fill(x_fill, y_fill, 'b', 'FaceAlpha', 0.1, 'EdgeColor', 'none');

ylabel('Water Volume (Million Tons)');
xlabel('Year');

yyaxis right
% 绘制库存
plot(results.Year, results.Ws / 1e6, '-', 'Color', [0.85 0.33 0.1], 'LineWidth', 2.5);
ylabel('Inventory Level (Million Tons)');
ylim([0, model.WS_max/1e6 * 1.2]);

title('Dynamic Inventory Balance & Dispatch Strategy');
legend('Annual Demand', 'Surplus Supply', 'Inventory Level', 'Location', 'NorthWest');
grid on;
ax = gca; ax.YAxis(1).Color = 'b'; ax.YAxis(2).Color = [0.85 0.33 0.1];

% --- 图2: 优化轨迹收敛 (Convergence) ---
subplot(2, 2, 3);
plot(results.Year, results.a, 'Color', [0.1 0.6 0.2], 'LineWidth', 2); hold on;
scatter(results.Year, results.a, 20, [0.1 0.6 0.2], 'filled', 'MarkerFaceAlpha', 0.6);

% 添加稳态线 (Steady State)
steady_a = mean(results.a(end-10:end));
yline(steady_a, 'r--', sprintf('Steady State: %.2f', steady_a), 'LineWidth', 1.5);

ylim([-0.1, 1.1]);
ylabel('Allocation Ratio (a)');
xlabel('Year');
title('Convergence of SE Allocation');
grid on;

% --- 图3: SA 算法能量下降 (SA Trace) ---
trace = struct2table(model.trace_history);
accepted = trace(trace.accepted == 1, :);

subplot(2, 2, 4);
plot(trace.iter, trace.E, 'Color', [0.7 0.7 0.7]); hold on; % 所有尝试
plot(accepted.iter, accepted.E, 'b-', 'LineWidth', 1.5); % 接受的路径
title('SA Optimization Trace (Last Year)');
xlabel('Iteration'); ylabel('Energy Function');
legend('All Attempts', 'Accepted Path');
grid on;

disp('Done. Enhanced plots generated.');