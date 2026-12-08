clear; clc; close all;

% 设置中文显示
set(0,'DefaultAxesFontName','SimSun');
set(0,'DefaultTextFontName','SimSun');

% 定义基本参数
T = 365*24*3600;  % 模拟时间为1年(秒)
dt = 3600;        % 时间步长(1小时)
Nx = 50;          % x方向网格数
Ny = 20;          % y方向网格数
dx = 0.02;        % 空间步长(m)
dy = dx;

% 材料和环境参数
k0 = 1e-7;       % 基础磨损系数
H0 = 2e9;         % 初始硬度(Pa)
beta = 1e-7;      % 硬度衰减系数
D = 1e-8;         % 扩散系数
A = dx*dy;        % 接触面积
m = 70;           % 平均人体质量(kg)
g = 9.81;         % 重力加速度
alpha = 0.2;      % 动态系数
omega = 2*pi;     % 步频
v0 = 0.5;         % 平均滑动速度

% 初始化矩阵
h = zeros(Ny, Nx);        % 磨损深度
h_history = [];           % 记录中心点磨损历史
t_points = 0:dt:T;        % 时间点
center_x = round(Nx/2);
center_y = round(Ny/2);
%
% 主循环
for t = t_points
    % 更新材料硬度
    H = H0*exp(-beta*t);
    
    % 计算当前法向力
    Fn = m*g*(1 + alpha*sin(omega*t));
    
    % 计算磨损系数（考虑温度和湿度影响）
    k = k0;  % 这里简化处理，实际应考虑温湿度影响
    
    % 计算单位时间磨损量
    dh = k*Fn*v0/(H*A)*dt;
    
    % 添加人流分布权重（高斯分布）
    [X,Y] = meshgrid(1:Nx, 1:Ny);
    weight = exp(-((X-center_x).^2 + (Y-center_y).^2)/(2*(Nx/6)^2));
    
    % 更新磨损深度
    h = h + dh*weight;
    
    % 添加扩散效应
    h = h + D*(del2(h)*dt/(dx^2));
    
    % 记录中心点磨损历史
    h_history = [h_history; h(center_y,center_x)];% 

    
    % 每月保存一次数据
    if mod(t, 30*24*3600) < dt
        month = round(t/(30*24*3600));
        % 保存磨损深度数据到Excel
        filename = sprintf('问题1_磨损深度_月份%d.xlsx', month);
        writematrix(h, filename);
    end
end

% 创建可视化结果
% 图1：最终磨损深度分布
figure('Position', [100 100 800 600]);% 

surf(X*dx*100, Y*dy*100, h*1000);
colorbar;
title('楼梯表面最终磨损深度分布');
xlabel('长度方向 (cm)');
ylabel('宽度方向 (cm)');
zlabel('磨损深度 (mm)');
saveas(gcf, '问题1_磨损深度分布.png');
print('问题1_磨损深度分布_高清', '-dpng', '-r300');

% 图2：中心点磨损深度随时间变化
figure('Position', [100 100 800 600]);
plot(t_points/86400, h_history*1000);
title('中心点磨损深度随时间变化');
xlabel('时间 (天)');
ylabel('磨损深度 (mm)');
grid on;
saveas(gcf, '问题1_磨损时间演化.png');
print('问题1_磨损时间演化_高清', '-dpng', '-r300');% 


% 图3：磨损等高线图
figure('Position', [100 100 800 600]);
contourf(X*dx*100, Y*dy*100, h*1000, 20);
colorbar;
title('楼梯表面磨损等高线图');
xlabel('长度方向 (cm)');
ylabel('宽度方向 (cm)');
saveas(gcf, '问题1_磨损等高线.png');
print('问题1_磨损等高线_高清', '-dpng', '-r300');

% 计算并保存关键统计数据
stats.max_wear = max(h(:))*1000;  % mm
stats.mean_wear = mean(h(:))*1000; % mm
stats.std_wear = std(h(:))*1000;  % mm
stats.final_center_wear = h(center_y,center_x)*1000; % mm% 


% 保存统计数据
T = table(stats.max_wear, stats.mean_wear, stats.std_wear, stats.final_center_wear, ...
    'VariableNames', {'最大磨损深度_mm', '平均磨损深度_mm', '磨损标准差_mm', '中心点磨损深度_mm'});
writetable(T, '问题1_磨损统计数据.xlsx');

% 打印关键统计数据
fprintf('最大磨损深度: %.3f mm\n', stats.max_wear);% 

fprintf('平均磨损深度: %.3f mm\n', stats.mean_wear);
fprintf('磨损标准差: %.3f mm\n', stats.std_wear);
fprintf('中心点磨损深度: %.3f mm\n', stats.final_center_wear);% 
