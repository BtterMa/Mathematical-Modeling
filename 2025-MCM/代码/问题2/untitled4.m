% 读取数据
data = readtable('stair_data.csv');

% 标准化处理
data.years = (data.years - mean(data.years)) / std(data.years);
data.frequency = (data.frequency - mean(data.frequency)) / std(data.frequency);
data.intensity = (data.intensity - mean(data.intensity)) / std(data.intensity);

% 缺失值处理
data = fillmissing(data, 'linear', 'DataVariables', {'years', 'frequency', 'intensity'});

% 将磨损部位转换为数值
data.wear_position = categorical(data.wear_position);
data.wear_position = double(data.wear_position);

% 提取特征和目标变量
X = data(:, {'years', 'frequency', 'intensity', 'wear_position'});
y = data.wear_depth;

% 划分训练集和测试集
cv = cvpartition(size(X, 1), 'HoldOut', 0.2);
X_train = X(training(cv), :);
y_train = y(training(cv));
X_test = X(test(cv), :);
y_test = y(test(cv));

% 选择模型：随机森林模型
model = TreeBagger(100, X_train, y_train, 'Method', 'regression');

% 模型训练
model = fitrensemble(X_train, y_train, 'Method', 'Bag', 'NumLearningCycles', 100);

% 模型验证
y_pred = predict(model, X_test);
mse = mean((y_pred - y_test).^2);
disp(['Mean Squared Error: ', num2str(mse)]);
% 变量重要性分析
imp = oobPermutedPredictorImportance(model);
disp('Variable Importance:');
disp(imp);

% 一致性验证
% 假设我们有另一组数据进行验证
validation_data = readtable('validation_data.csv');
validation_data.years = (validation_data.years - mean(validation_data.years)) / std(validation_data.years);
validation_data.frequency = (validation_data.frequency - mean(validation_data.frequency)) / std(validation_data.frequency);
validation_data.intensity = (validation_data.intensity - mean(validation_data.intensity)) / std(validation_data.intensity);
validation_data.wear_position = categorical(validation_data.wear_position);
validation_data.wear_position = double(validation_data.wear_position);

X_val = validation_data(:, {'years', 'frequency', 'intensity', 'wear_position'});
y_val = validation_data.wear_depth;

y_val_pred = predict(model, X_val);
mse_val = mean((y_val_pred - y_val).^2);
disp(['Validation Mean Squared Error: ', num2str(mse_val)]);