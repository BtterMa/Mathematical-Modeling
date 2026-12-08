%% Generate example data (normal + extreme cases)
rng(0); % Fix random seed for reproducibility
n_samples = 1000;

% Normal data (80% of samples)
normal_data = struct();
normal_data.usage_freq = 100 + 400*rand(n_samples*0.8, 1);
normal_data.rainfall = 500 + 700*rand(n_samples*0.8, 1);
normal_data.temperature = -10 + 40*rand(n_samples*0.8, 1);
normal_data.wear_rate = 0.1*normal_data.usage_freq + 0.05*normal_data.rainfall + 0.02*normal_data.temperature + randn(n_samples*0.8, 1);

% Extreme data (20% of samples, including high usage and heavy rain/low temperature)
extreme_data = struct();
extreme_data.usage_freq = 800 + 200*rand(n_samples*0.2, 1); % Extreme usage frequency
extreme_data.rainfall = 1500 + 500*rand(n_samples*0.2, 1);  % Extreme rainfall
extreme_data.temperature = -30 + 10*rand(n_samples*0.2, 1); % Extreme low temperature
extreme_data.wear_rate = 0.1*extreme_data.usage_freq + 0.05*extreme_data.rainfall + 0.02*extreme_data.temperature + 3*randn(n_samples*0.2, 1);

% Combine data and label extreme cases
data = struct();
fields = fieldnames(normal_data);
for i = 1:length(fields)
    data.(fields{i}) = [normal_data.(fields{i}); extreme_data.(fields{i})];
end
data.is_extreme = [zeros(n_samples*0.8, 1); ones(n_samples*0.2, 1)]; % Label: 0=normal, 1=extreme

%% Split into training set (normal data) and test set (extreme data)
train_idx = data.is_extreme == 0;
test_idx = data.is_extreme == 1;

X_train = [data.usage_freq(train_idx), data.rainfall(train_idx), data.temperature(train_idx)];
y_train = data.wear_rate(train_idx);

X_test = [data.usage_freq(test_idx), data.rainfall(test_idx), data.temperature(test_idx)];
y_test = data.wear_rate(test_idx);

%% Train model (example: linear regression, replace with actual model)
model = fitlm(X_train, y_train, 'linear');

%% Predict and evaluate
y_pred_normal = predict(model, X_train); % Predict on normal data
y_pred_extreme = predict(model, X_test);  % Predict on extreme data

% Calculate evaluation metrics
mae_normal = mean(abs(y_pred_normal - y_train));
mae_extreme = mean(abs(y_pred_extreme - y_test));

fprintf('MAE on normal data: %.2f mm/year\nMAE on extreme data: %.2f mm/year\n', mae_normal, mae_extreme);

%% Plot predicted vs true values
figure;
subplot(1,2,1);
scatter(y_train, y_pred_normal, 'b');
hold on; plot([min(y_train), max(y_train)], [min(y_train), max(y_train)], 'r--', 'LineWidth', 1.5);
xlabel('True wear rate'); ylabel('Predicted wear rate'); title('Prediction performance on normal data');
grid on;

subplot(1,2,2);
scatter(y_test, y_pred_extreme, 'r');
hold on; plot([min(y_test), max(y_test)], [min(y_test), max(y_test)], 'b--', 'LineWidth', 1.5);
xlabel('True wear rate'); ylabel('Predicted wear rate'); title('Prediction performance on extreme data');
grid on;

%% Error distribution histogram
figure;
subplot(1,2,1);
histogram(y_pred_normal - y_train, 20, 'FaceColor', 'b');
xlabel('Prediction error'); ylabel('Frequency'); title('Error distribution on normal data');

subplot(1,2,2);
histogram(y_pred_extreme - y_test, 20, 'FaceColor', 'r');
xlabel('Prediction error'); ylabel('Frequency'); title('Error distribution on extreme data');

%% Generate extreme test data for storm scenario (rainfall > 2000mm)
storm_scenario.usage_freq = 100 + 400*rand(100, 1);
storm_scenario.rainfall = 2000 + 500*rand(100, 1); % Extreme rainfall
storm_scenario.temperature = -10 + 40*rand(100, 1);
storm_scenario.wear_rate = 0.1*storm_scenario.usage_freq + 0.05*storm_scenario.rainfall + 0.02*storm_scenario.temperature + 5*randn(100, 1);

% Predict and evaluate
X_storm = [storm_scenario.usage_freq, storm_scenario.rainfall, storm_scenario.temperature];
y_pred_storm = predict(model, X_storm);
mae_storm = mean(abs(y_pred_storm - storm_scenario.wear_rate));

fprintf('MAE on storm scenario: %.2f mm/year\n', mae_storm);

%% Conclusion
fprintf('\n=== Model Credibility Assessment ===\n');
if mae_normal < 1 && mae_extreme < 2
    fprintf('The model performs well on both normal and extreme data, with MAE values of %.2f and %.2f mm/year respectively.\n', mae_normal, mae_extreme);
    fprintf('This indicates that the model is reliable and can be used for predicting wear rates under various conditions.\n');
else
    fprintf('The model performance is satisfactory on normal data (MAE: %.2f mm/year), but needs improvement on extreme data (MAE: %.2f mm/year).\n', mae_normal, mae_extreme);
    fprintf('Consider using more sophisticated models or incorporating additional features to improve performance on extreme cases.\n');
end