classdef Q3 < Q1
    % Q3: 包含 Python 版本的高级逻辑 (Refill Strategy & Inner Loop SA)
    
    properties
        water_per_cap
        scale_factor = 20.0
        
        Qse_base
        Qrocket_base
        
        WS_max = 1e8 % 100 M tons
        WS
        
        % 模拟退火参数 (与 Python 保持一致)
        T_start = 100.0
        T_end = 1e-3
        gamma = 0.90
        N_mc = 500
        nabta = 0.6
        
        trace_history
    end
    
    methods
        function obj = Q3(FGI, C_RB, water_per_cap)
            if nargin < 1, FGI = 593; end
            if nargin < 2, C_RB = 21464577.32; end
            if nargin < 3, water_per_cap = 541.87; end
            
            obj@Q1(FGI, C_RB);
            
            obj.water_per_cap = water_per_cap;
            obj.Qse_base = obj.Qse * obj.scale_factor;
            obj.Qrocket_base = obj.Qrocket * obj.scale_factor;
            obj.WS = obj.WS_max * 0.5; % 初始 50%
            obj.trace_history = [];
        end
        
        function dem = predict_demand(obj, ~)
            % 简化版需求模型
            P_stable = 1e5; 
            w_p = obj.water_per_cap;
            r_cyc = 0.9;
            W_person = w_p * P_stable * (1 - r_cyc);
            W_build = W_person * 0.25;
            dem = W_person + W_build;
        end
        
        function [Tc_arr, C_arr, Cap_arr] = calculate_mc_vectorized(obj, alpha, task_weight, n_samples)
            % 对应 Python: np.random.uniform(0.8, 1.0)
            noise_se = 0.8 + 0.2 * rand(n_samples, 1);
            noise_rk = 0.8 + 0.2 * rand(n_samples, 1);
            
            Qse_eff = obj.Qse_base * noise_se;
            Qrk_eff = obj.Qrocket_base * noise_rk;
            
            % 防止除以零 (Python logic: where=Q>1e-6)
            % MATLAB 中我们使用 max(Q, 1e-6)
            t_se = (alpha * task_weight) ./ max(Qse_eff, 1e-6);
            t_rk = ((1-alpha) * task_weight) ./ max(Qrk_eff, 1e-6);
            
            if alpha <= 1e-9, t_se(:) = 0; end
            if alpha >= 1.0 - 1e-9, t_rk(:) = 0; end
            
            Tc_arr = max(t_se, t_rk);
            
            % 成本计算
            term1 = alpha * task_weight * obj.Ce;
            term2 = obj.Ce * (1 - obj.b_factor) * task_weight;
            term3 = (1 - alpha) * task_weight * obj.C_RM;
            term4 = (1 - alpha) * task_weight * obj.C_RB / obj.MI;
            
            C_scalar = term1 + term2 + term3 + term4;
            C_arr = repmat(C_scalar, n_samples, 1);
            
            Cap_arr = Qse_eff + Qrk_eff;
        end
        
        function score = energy_function(obj, alpha, task_weight, current_ws, C_base, T_base)
            [Tc_arr, C_arr, Cap_arr] = obj.calculate_mc_vectorized(alpha, task_weight, obj.N_mc);
            
            P_arr = zeros(obj.N_mc, 1);
            
            % 1. 时间惩罚 (Python: > 1.05)
            P_arr(Tc_arr > 1.05) = P_arr(Tc_arr > 1.05) + 1e9;
            
            % 2. 库存惩罚
            supplied = min(task_weight, Cap_arr);
            ws_next_arr = current_ws + supplied - task_weight;
            
            mask_low = ws_next_arr < 0;
            mask_high = ws_next_arr > obj.WS_max;
            
            P_arr(mask_low) = P_arr(mask_low) + 1e9;
            P_arr(mask_high) = P_arr(mask_high) + 1e9;
            
            scores = obj.nabta * (C_arr / C_base) + (1 - obj.nabta) * (Tc_arr / T_base) + P_arr;
            score = mean(scores);
        end
        
        function [best_a, history] = simulated_annealing(obj, W_demand, current_ws)
            obj.trace_history = [];
            
            a_curr = 0.5;
            T = obj.T_start;
            
            % 基准值
            [tc_b, cc_b, ~] = obj.calculate_mc_vectorized(0.8, W_demand, 10);
            c_base = mean(cc_b);
            t_base = mean(tc_b);
            if t_base < 1e-6, t_base = 1.0; end
            
            E_curr = obj.energy_function(a_curr, W_demand, current_ws, c_base, t_base);
            best_a = a_curr;
            best_E = E_curr;
            iter_cnt = 0;
            
            obj.record_trace(iter_cnt, T, a_curr, E_curr, true, a_curr, E_curr);
            
            while T > obj.T_end
                % === Python 改进: 内循环 5 次 ===
                % for _ in range(5)
                for k = 1:5 
                    iter_cnt = iter_cnt + 1;
                    
                    sigma = 0.1;
                    if T > 50, sigma = 0.1; else, sigma = 0.01; end
                    
                    % 扰动
                    delta = randn() * sigma; 
                    a_new = max(0.0, min(1.0, a_curr + delta));
                    
                    E_new = obj.energy_function(a_new, W_demand, current_ws, c_base, t_base);
                    
                    delta_E = E_new - E_curr;
                    accepted = false;
                    
                    if delta_E < 0 || rand() < exp(-delta_E / T)
                        a_curr = a_new;
                        E_curr = E_new;
                        accepted = true;
                        if E_curr < 1e8 % 只记录有效解
                            best_a = a_new;
                            best_E = E_new;
                        end
                    end
                    
                    obj.record_trace(iter_cnt, T, a_new, E_new, accepted, a_curr, E_curr);
                end
                
                T = T * obj.gamma;
            end
            history = obj.trace_history;
        end
        
        function record_trace(obj, iter, T, a, E, accepted, curr_a, curr_E)
            new_entry = struct('iter', iter, 'T', T, 'a', a, 'E', E, ...
                               'accepted', accepted, 'current_a', curr_a, 'current_E', curr_E);
            if isempty(obj.trace_history)
                obj.trace_history = new_entry;
            else
                obj.trace_history(end+1) = new_entry;
            end
        end
        
        function results_tbl = run_simulation(obj, start_year, end_year)
            curr_ws = obj.WS;
            years = start_year:end_year;
            n = length(years);
            
            res_list = struct('Year', cell(n,1), 'Ws', cell(n,1), 'a', cell(n,1), ...
                              'Cost', cell(n,1), 'Demand', cell(n,1), 'Target', cell(n,1));
            
            for i = 1:n
                yr = years(i);
                W_dem = obj.predict_demand(yr);
                
                % === Python 改进: 主动补货策略 (Refill Strategy) ===
                % if curr_ws < target_fill ...
                target_fill = obj.WS_max * 0.8;
                if curr_ws < target_fill
                    gap = target_fill - curr_ws;
                    % 尝试额外运输缺口的 20%
                    W_target = W_dem + gap * 0.2;
                else
                    W_target = W_dem;
                end
                
                % 运行 SA 优化
                [best_a, ~] = obj.simulated_annealing(W_target, curr_ws);
                
                % 实际执行 (Realization)
                % 加入随机性计算实际交付量
                noise_se = 0.8 + 0.2 * rand();
                noise_rk = 0.8 + 0.2 * rand();
                
                % 实际容量
                Qeff = (best_a * obj.Qse_base * noise_se) + ((1-best_a) * obj.Qrocket_base * noise_rk);
                
                % 估算实际时间 (简化逻辑)
                t_se = (best_a * W_target) / (obj.Qse_base * noise_se);
                if best_a <= 1e-9, t_se = 0; end
                t_rk = ((1-best_a) * W_target) / (obj.Qrocket_base * noise_rk);
                if best_a >= 1.0-1e-9, t_rk = 0; end
                
                T_actual = max(t_se, t_rk);
                
                if T_actual <= 1.05 % 允许 5% 延误
                    W_delivered = W_target;
                else
                    % 超时则只能运这么多
                    W_delivered = Qeff * 1.0; 
                end
                
                % 更新库存
                ws_next = curr_ws + W_delivered - W_dem;
                ws_next = max(0, min(obj.WS_max, ws_next));
                
                % 记录结果
                term1 = best_a * W_target * obj.Ce;
                term2 = obj.Ce * (1 - obj.b_factor) * W_target;
                term3 = (1 - best_a) * W_target * obj.C_RM;
                term4 = (1 - best_a) * W_target * obj.C_RB / obj.MI;
                Cost_real = term1 + term2 + term3 + term4;
                
                res_list(i).Year = yr;
                res_list(i).Ws = ws_next;
                res_list(i).a = best_a;
                res_list(i).Cost = Cost_real;
                res_list(i).Demand = W_dem;
                res_list(i).Target = W_target;
                
                curr_ws = ws_next;
                
                if mod(yr - start_year, 10) == 0
                    fprintf('Year %d | Dem: %.1fM | Target: %.1fM | a: %.2f | WS: %.1fM\n', ...
                        yr, W_dem/1e6, W_target/1e6, best_a, ws_next/1e6);
                end
            end
            results_tbl = struct2table(res_list);
        end
    end
end