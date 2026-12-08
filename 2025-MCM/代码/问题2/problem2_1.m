clear; clc; close all;

% 设置中文显示
set(0,'DefaultAxesFontName','SimSun');
set(0,'DefaultTextFontName','SimSun');

% 基本参数设置
T = 365*24*3600;    % 模拟时间1年(秒)
dt = 3600;          % 时间步长1小时
Nx = 50;            % x方向网格数
Ny = 20;            % y方向网格数
dx = 0.02;          % 空间步长(m) 
dy = dx;

% 材料和物理参数
k0 = 1e-7;          % 基础磨损系数
H0 = 2e9;           % 初始硬度(Pa)
beta = 1e-7;        % 硬度衰减系数
D = 1e-8;           % 扩散系数
m = 70;             % 平均人体质量(kg)
g = 9.81;           % 重力加速度
A = dx*dy;          % 接触面积

% 人流参数
lambda0 = 100;      % 基础流量(人/小时)
alpha = 0.3;        % 日周期变化系数
beta_annual = 0.1;  % 年周期变化系数
omega_day = 2*pi/24;% 日周期频率
T_year = 365*24;    % 年周期(小时)

% 初始化矩阵
h = zeros(Ny, Nx);           % 磨损深度
v_field = zeros(Ny, Nx, 2);  % 速度场
flow_history = [];           % 流量历史
direction_ratio = [];        % 方向比例历史
usage_pattern = [];          % 使用模式历史% 

% 主循环
for t = 0:dt:T
    % 更新硬度
    H = H0*exp(-beta*t);
    
    % 计算当前流量(考虑日周期和年周期)
    hour = mod(t/3600, 24);
    day = floor(t/(24*3600));
    lambda = lambda0*(1 + alpha*sin(omega_day*hour) + ...
             beta_annual*sin(2*pi*day/365));
    
    % 生成人流分布(双高斯模式模拟并排行走)
    [X,Y] = meshgrid(1:Nx, 1:Ny);
    sigma = Nx/8;
    pattern1 = exp(-((X-Nx/3).^2 + (Y-Ny/2).^2)/(2*sigma^2));
    pattern2 = exp(-((X-2*Nx/3).^2 + (Y-Ny/2).^2)/(2*sigma^2));
    pattern = pattern1 + pattern2;
    pattern = pattern/max(pattern(:));% 

    
    % 计算上下行比例(随时间变化)
    up_ratio = 0.5 + 0.3*sin(omega_day*hour);
    
    % 更新磨损深度
    dh = lambda*dt*k0/(H*A)*(up_ratio*pattern + (1-up_ratio)*flipud(pattern));
    h = h + dh;
    
    % 添加扩散效应
    h = h + D*(del2(h)*dt/(dx^2));
    
    % 记录历史数据
    flow_history = [flow_history; lambda];
    direction_ratio = [direction_ratio; up_ratio];
    usage_pattern = [usage_pattern; sum(pattern(:))];
    
    % 每月保存数据
    if mod(t, 30*24*3600) < dt
        month = round(t/(30*24*3600));
        writematrix(h, sprintf('问题2_磨损深度_月份%d.xlsx', month));
    end
end

% 可视化结果
% 1. 最终磨损分布
figure('Position', [100 100 800 600]);

remaining_thickness = 1.9 - h*1000; % 计算剩余厚度(单位：mm)
surf(X*dx*100, Y*dy*100, remaining_thickness); % z值改为剩余厚度
colorbar;
title('楼梯表面最终磨损深度分布');
xlabel('长度方向 (cm)');
ylabel('宽度方向 (cm)');
zlabel('磨损深度 (mm)');
saveas(gcf, '问题2_磨损深度分布.png');
print('问题2_磨损深度分布_高清', '-dpng', '-r300');

% 2. 流量变化
t_days = (0:dt:T)/86400;
figure('Position', [100 100 800 600]);% %原创作者：B站北城single
plot(t_days, flow_history);
title('人流量随时间变化');
xlabel('时间 (天)');
ylabel('流量 (人/小时)');
grid on;
saveas(gcf, '问题2_流量变化.png');
print('问题2_流量变化_高清', '-dpng', '-r300');


% 3. 方向比例变化
figure('Position', [100 100 800 600]);
plot(t_days, direction_ratio);
title('上行比例随时间变化');
xlabel('时间 (天)');
ylabel('上行比例');
grid on;
saveas(gcf, '问题2_方向比例.png');
print('问题2_方向比例_高清', '-dpng', '-r300');% 


% 4. 磨损横截面
figure('Position', [100 100 800 600]);
mid_y = round(Ny/2);
plot(X(1,:)*dx*100, h(mid_y,:)*1000);
title('楼梯中线磨损剖面');
xlabel('长度方向 (cm)');
ylabel('磨损深度 (mm)');
grid on;
saveas(gcf, '问题2_磨损剖面.png');
print('问题2_磨损剖面_高清', '-dpng', '-r300');% 


% 计算统计数据
stats.max_wear = max(h(:))*1000;
stats.mean_wear = mean(h(:))*1000;
stats.std_wear = std(h(:))*1000;
stats.avg_flow = mean(flow_history);
stats.up_ratio_avg = mean(direction_ratio);
stats.usage_pattern_avg = mean(usage_pattern);

% 保存统计数据
T = table(stats.max_wear, stats.mean_wear, stats.std_wear, ...
    stats.avg_flow, stats.up_ratio_avg, stats.usage_pattern_avg, ...
    'VariableNames', {'最大磨损深度_mm', '平均磨损深度_mm', '磨损标准差_mm', ...
    '平均流量_人每小时', '平均上行比例', '平均使用模式指数'});% 

writetable(T, '问题2_统计数据.xlsx');

% 打印关键统计数据
fprintf('最大磨损深度: %.3f mm\n', stats.max_wear);% 

fprintf('平均磨损深度: %.3f mm\n', stats.mean_wear);
fprintf('磨损标准差: %.3f mm\n', stats.std_wear);
fprintf('平均流量: %.1f 人/小时\n', stats.avg_flow);
fprintf('平均上行比例: %.2f\n', stats.up_ratio_avg);
fprintf('平均使用模式指数: %.2f\n', stats.usage_pattern_avg);