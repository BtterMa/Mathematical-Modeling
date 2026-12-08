function [df_water, df_co2, df_pop, df_launch] = load_data()
    % load_data: 增强版
    % 1. 自动修复列名
    % 2. 自动去除 NaN (对应 Python dropna)
    
    disp('Loading datasets (Enhanced Mode)...');

    water_file = fullfile('data', 'global-freshwater-use-over-the-long-run.csv');
    population_file = fullfile('data', 'population.csv');
    
    % --- 1. 读取 Water Data ---
    if exist(water_file, 'file')
        opts = detectImportOptions(water_file);
        opts.VariableNamingRule = 'preserve'; % 尝试保留原始列名
        df_water = readtable(water_file, opts);
        
        % 修复列名
        vars = df_water.Properties.VariableNames;
        for i = 1:length(vars)
            if contains(vars{i}, 'Freshwater', 'IgnoreCase', true)
                df_water.Properties.VariableNames{i} = 'FreshwaterUse';
            elseif contains(vars{i}, 'Entity', 'IgnoreCase', true)
                df_water.Properties.VariableNames{i} = 'Entity';
            elseif contains(vars{i}, 'Year', 'IgnoreCase', true)
                df_water.Properties.VariableNames{i} = 'Year';
            end
        end
        
        % 清洗：筛选 World + 去除空值 (对应 Python dropna)
        if ismember('Entity', df_water.Properties.VariableNames)
             df_water = df_water(strcmp(df_water.Entity, 'World'), :);
        end
        
        if ismember('FreshwaterUse', df_water.Properties.VariableNames)
            df_water = rmmissing(df_water, 'DataVariables', 'FreshwaterUse');
            % 单位转换
            df_water.FreshwaterUse = df_water.FreshwaterUse * 0.043; 
        end
    else
        error('找不到文件: %s', water_file);
    end

    % --- 2. 读取 Population Data ---
    if exist(population_file, 'file')
        opts = detectImportOptions(population_file);
        opts.VariableNamingRule = 'preserve';
        df_pop = readtable(population_file, opts);
        
        % 智能查找 Population 列
        vars = df_pop.Properties.VariableNames;
        pop_col_idx = [];
        for i = 1:length(vars)
            if contains(vars{i}, 'Pop', 'IgnoreCase', true) && ~ismember(vars{i}, {'Year', 'Entity', 'Code'})
                pop_col_idx = i;
                break;
            end
        end
        
        if ~isempty(pop_col_idx)
            df_pop.Properties.VariableNames{pop_col_idx} = 'Population';
        else
            % Fallback: 假设最后一列是数据
            df_pop.Properties.VariableNames{end} = 'Population';
        end

        % 清洗
        if ismember('Entity', df_pop.Properties.VariableNames)
            df_pop = df_pop(strcmp(df_pop.Entity, 'World'), :);
        end
        % 去除空值 (对应 Python dropna)
        df_pop = rmmissing(df_pop, 'DataVariables', 'Population');
        
    else
        error('找不到文件: %s', population_file);
    end

    df_co2 = table(); 
    df_launch = table();
end