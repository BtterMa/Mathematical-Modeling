function water_per_cap = get_water_parameters(draw_plots)
    % 对应 get_water.py
    if nargin < 1
        draw_plots = false;
    end

    [df_water, ~, df_pop, ~] = load_data();

    % --- 1. 人口模型 (Logistic Growth) ---
    pop_years = df_pop.Year;
    pop_vals = df_pop.Population;
    t_pop = pop_years - pop_years(1);

    % Logistic 函数: K / (1 + (K/P0 - 1)*exp(-r*t))
    logistic_fun = @(p, t) p(1) ./ (1 + (p(1)./p(2) - 1) .* exp(-p(3) .* t));
    
    % 初始猜测 [K, P0, r]
    p0_guess = [1.2e10, pop_vals(1), 0.02];
    lb = [max(pop_vals), 0, 0];
    ub = [Inf, Inf, Inf];

    % 拟合
    options = optimoptions('lsqcurvefit', 'Display', 'off');
    try
        popt_pop = lsqcurvefit(logistic_fun, p0_guess, t_pop, pop_vals, lb, ub, options);
    catch
        popt_pop = p0_guess; % Fallback
    end
    
    % 预测 2050 人口
    pop_2050 = logistic_fun(popt_pop, 2050 - pop_years(1));

    % --- 2. 用水量模型 ---
    water_years = df_water.Year;
    water_vals = df_water.FreshwaterUse;
    t_water = water_years - water_years(1);
    
    p0_guess_w = [5e12, water_vals(1), 0.02];
    lb_w = [max(water_vals), 0, 0];
    
    try
        popt_water = lsqcurvefit(logistic_fun, p0_guess_w, t_water, water_vals, lb_w, ub, options);
    catch
        popt_water = p0_guess_w;
    end
    
    % 预测 2050 用水量
    water_2050 = logistic_fun(popt_water, 2050 - water_years(1));

    % 计算人均 (m3)
    water_per_cap = water_2050 / pop_2050;

    fprintf('2050 预测人口: %.2f Billion\n', pop_2050 / 1e9);
    fprintf('2050 预测用水: %.2f Billion m3\n', water_2050 / 1e9);
    fprintf('人均用水参数: %.4f\n', water_per_cap);

    if draw_plots
        figure('Name', 'Water Parameters Fit');
        subplot(1,2,1);
        plot(pop_years, pop_vals, 'bo'); hold on;
        t_plot = linspace(0, 100, 100);
        plot(pop_years(1)+t_plot, logistic_fun(popt_pop, t_plot), 'r-');
        title('Population');
        
        subplot(1,2,2);
        plot(water_years, water_vals, 'bo'); hold on;
        t_plot_w = linspace(0, 100, 100);
        plot(water_years(1)+t_plot_w, logistic_fun(popt_water, t_plot_w), 'r-');
        title('Water Usage');
    end
end