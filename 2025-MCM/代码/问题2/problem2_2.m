clear; clc; close all;

% 设置中文显示
set(0,'DefaultAxesFontName','SimSun');
set(0,'DefaultTextFontName','SimSun');% 


% 读取测量的磨损数据（这里模拟测量数据）
Nx = 50; Ny = 20;
dx = 0.02; dy = dx;
[X,Y] = meshgrid(1:Nx, 1:Ny);

% 模拟测量得到的磨损深度数据（实际应该是从测量获得）
h_measured = zeros(Ny, Nx);
for i = 1:Ny
    for j = 1:Nx
        % 模拟双峰磨损分布% 

        h_measured(i,j) = 2e-3*exp(-((j-Nx/3)^2 + (i-Ny/2)^2)/(2*(Nx/8)^2)) + ...
                         1.5e-3*exp(-((j-2*Nx/3)^2 + (i-Ny/2)^2)/(2*(Nx/8)^2));
    end
end
h_measured = h_measured + 0.2e-3*randn(size(h_measured)); % 添加测量噪声% 

% 人流模式识别算法
% 1. 提取主要磨损模式
[U,S,V] = svd(h_measured);
n_modes = 3; % 选取主要模式数
principal_modes = U(:,1:n_modes)*S(1:n_modes,1:n_modes)*V(:,1:n_modes)';% 

% 2. 分析横向分布特征
width_profile = mean(h_measured, 1);
[peaks,locs] = findpeaks(width_profile);
peak_distances = diff(locs*dx);

% 3. 分析纵向不对称性
length_profile = mean(h_measured, 2);
asymmetry = skewness(length_profile);% 


% 4. 聚类分析识别使用模式
normalized_h = h_measured/max(h_measured(:));
[idx,C] = kmeans(normalized_h(:), 3);
pattern_map = reshape(idx, size(h_measured));

% 5. 基于磨损梯度估计方向性
[gx,gy] = gradient(h_measured, dx, dy);
direction_strength = atan2(mean(gy(:)), mean(gx(:)));

% 结果可视化
% 1. 原始磨损深度分布
figure('Position', [100 100 800 600]);
surf(X*dx*100, Y*dy*100, h_measured*1000);% 
colorbar;
title('测量的楼梯表面磨损深度分布');
xlabel('长度方向 (cm)');
ylabel('宽度方向 (cm)');
zlabel('磨损深度 (mm)');
saveas(gcf, '问题2_测量磨损分布.png');
print('问题2_测量磨损分布_高清', '-dpng', '-r300');

% 2. 主要模式分解
figure('Position', [100 100 800 600]);
subplot(2,2,1);
surf(X*dx*100, Y*dy*100, principal_modes*1000);
title('主要磨损模式');
xlabel('长度方向 (cm)');
ylabel('宽度方向 (cm)');% 

zlabel('深度 (mm)');

% 3. 横向分布特征
subplot(2,2,2);
plot(X(1,:)*dx*100, width_profile*1000);
hold on;
plot(locs*dx*100, peaks*1000, 'ro');
title('横向磨损分布');
xlabel('宽度位置 (cm)');
ylabel('平均磨损深度 (mm)');% 

grid on;

% 4. 使用模式分类
subplot(2,2,3);
imagesc(pattern_map);
colorbar;
title('使用模式分类');
xlabel('长度方向');
ylabel('宽度方向');

% 5. 磨损梯度方向
subplot(2,2,4);
quiver(X*dx*100, Y*dy*100, gx, gy);
title('磨损梯度方向');
xlabel('长度方向 (cm)');% 

ylabel('宽度方向 (cm)');

saveas(gcf, '问题2_模式分析.png');
print('问题2_模式分析_高清', '-dpng', '-r300');

% 分析结果统计
stats.peak_distance = mean(peak_distances)*100; % 转换为cm
stats.asymmetry = asymmetry;% 

stats.direction_angle = direction_strength*180/pi;
stats.pattern_types = length(unique(idx));
stats.max_wear = max(h_measured(:))*1000;
stats.mean_wear = mean(h_measured(:))*1000;
stats.std_wear = std(h_measured(:))*1000;

% 保存统计结果
T = table(stats.peak_distance, stats.asymmetry, stats.direction_angle, ...
    stats.pattern_types, stats.max_wear, stats.mean_wear, stats.std_wear, ...
    'VariableNames', {'峰值间距_cm', '不对称性指数', '主导方向角度', ...
    '使用模式类型数', '最大磨损深度_mm', '平均磨损深度_mm', '磨损标准差_mm'});
writetable(T, '问题2_分析结果.xlsx');% 
% 打印关键结果
fprintf('峰值间距: %.2f cm\n', stats.peak_distance);
fprintf('不对称性指数: %.3f\n', stats.asymmetry);
fprintf('主导方向角度: %.1f 度\n', stats.direction_angle);
fprintf('识别的使用模式类型数: %d\n', stats.pattern_types);
fprintf('最大磨损深度: %.3f mm\n', stats.max_wear);
fprintf('平均磨损深度: %.3f mm\n', stats.mean_wear);
fprintf('磨损标准差: %.3f mm\n', stats.std_wear);

% 根据分析结果推断人流特征
fprintf('\n人流特征推断：\n');
if stats.peak_distance > 30
    fprintf('通行方式：并排行走（峰值间距%.1f cm）\n', stats.peak_distance);
else
    fprintf('通行方式：单列行进（峰值间距%.1f cm）\n', stats.peak_distance);
end

if abs(stats.asymmetry) > 0.1
    fprintf('方向性：存在明显的主导方向（不对称性指数%.3f）\n', stats.asymmetry);
else
    fprintf('方向性：双向通行基本平衡（不对称性指数%.3f）\n', stats.asymmetry);
end

usage_intensity = stats.mean_wear/0.002; % 假设参考磨损深度为2mm
fprintf('使用强度：%.1f%%（相对参考值）\n', usage_intensity*100);