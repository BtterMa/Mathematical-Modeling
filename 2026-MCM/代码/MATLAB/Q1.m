classdef Q1 < handle
    % 对应 Q1.py 中的 class Q1
    
    properties
        FGI
        C_RB
        
        NUM_SE_PORTS = 3
        NUM_LAUNCH_LOCATIONS = 10
        M = 1e8
        MI = 125
        
        C_RM = 5000     % Variable Cost per ton
        Qeu = 179000    % Earth-Apex throughput
        Qed = 200000    % Apex-Moon throughput
        Ce = 1000       % Unit Cost per Ton (Elevator)
        b_factor = 0.05 % Maintenance/Fuel
        
        Qse
        Cse
        Qrocket
    end
    
    methods
        function obj = Q1(FGI, C_RB)
            if nargin < 1, FGI = 593; end
            if nargin < 2, C_RB = 21464577.32; end
            
            obj.FGI = FGI;
            obj.C_RB = C_RB;
            
            % 计算基础容量
            obj.Qse = obj.NUM_SE_PORTS * min(obj.Qeu, obj.Qed);
            obj.Cse = obj.Ce + obj.Ce * (1 - obj.b_factor);
            
            obj.Qrocket = obj.FGI * obj.MI * obj.NUM_LAUNCH_LOCATIONS;
            
            fprintf('\n--- Q1 Parameters ---\n');
            fprintf('Target M: %.1f M Tons\n', obj.M/1e6);
            fprintf('SE Capacity: %.0f t/yr\n', obj.Qse);
            fprintf('Rocket Capacity: %.0f t/yr\n', obj.Qrocket);
        end
    end
end