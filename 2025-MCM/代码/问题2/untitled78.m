% 参数定义
m = 10; % 质量，单位kg
g = 9.8; % 重力加速度，单位m/s^2
a = 0.1; % 振幅系数
omega = 2*pi; % 角频率，单位rad/s

% 计算周期
T = 2*pi / omega;

% 时间范围，从0到3/8周期
t = linspace(0, 3*T/8, 1000);

% 计算力F
F = m*g + a*(1 + a*sin(omega*t));

% 绘制曲线
figure;
plot(t, F, 'LineWidth', 2);
xlabel('t (s)');
ylabel('F (N)');
title('Staircase Load Curve for 3/8 Period');
grid on;