function results = flc_evaluate()
% FLC_EVALUATE Task 2A: Evaluate and visualize the Assistive Care FLC
%
% Loads/generates dataset, builds the FIS, evaluates performance,
% and generates all required visualizations:
%   - Membership function plots
%   - Control surface plots (3D)
%   - Rule activation viewer
%   - Predicted vs ideal scatter plots

    fprintf('========== TASK 2A: FLC Evaluation ==========\n');

    % ── Load or generate dataset ──────────────────────────────────────────
    data_path = 'data/smart_home_data.csv';
    if ~isfile(data_path)
        fprintf('Generating dataset...\n');
        generate_dataset(500);
    end
    data = readtable(data_path);
    fprintf('Loaded %d samples from %s\n', height(data), data_path);

    % ── Build FIS ─────────────────────────────────────────────────────────
    fis = build_smart_home_flc();
    fprintf('\nFIS Name: %s\n', fis.Name);
    fprintf('Inputs:  %d  |  Outputs:  %d  |  Rules:  %d\n', ...
        numel(fis.Inputs), numel(fis.Outputs), numel(fis.Rules));
    fprintf('AndMethod: %s  |  DefuzzMethod: %s\n', ...
        fis.AndMethod, fis.DefuzzificationMethod);

    % ── Evaluate on full dataset ──────────────────────────────────────────
    inputs = [data.temperature, data.light_level, data.time_of_day];
    outputs = evalfis(fis, inputs);

    pred_heater = outputs(:,1);
    pred_fan = outputs(:,2);
    pred_light = outputs(:,3);

    % ── Compute metrics ───────────────────────────────────────────────────
    mse_heater = mean((pred_heater - data.heater).^2);
    mse_fan = mean((pred_fan - data.fan_speed).^2);
    mse_light = mean((pred_light - data.light_brightness).^2);
    mse_total = (mse_heater + mse_fan + mse_light) / 3;

    mae_heater = mean(abs(pred_heater - data.heater));
    mae_fan = mean(abs(pred_fan - data.fan_speed));
    mae_light = mean(abs(pred_light - data.light_brightness));
    mae_total = (mae_heater + mae_fan + mae_light) / 3;

    fprintf('\n=== Performance Metrics ===\n');
    fprintf('Heater:  MSE=%.4f  MAE=%.2f%%\n', mse_heater, mae_heater);
    fprintf('Fan:     MSE=%.4f  MAE=%.2f%%\n', mse_fan, mae_fan);
    fprintf('Light:   MSE=%.4f  MAE=%.2f%%\n', mse_light, mae_light);
    fprintf('Overall: MSE=%.4f  MAE=%.2f%%\n', mse_total, mae_total);

    % ── Generate visualizations (2 consolidated figures) ──────────────────

    % ── FIGURE 1: Membership functions + Predictions ──────────────────────
    fig1 = figure('Name', 'FLC: MFs & Predictions', ...
                  'Position', [50 50 1200 900]);
    % Row 1: Input MFs
    for i = 1:3
        subplot(4,3,i);
        plotmf(fis, 'input', i);
        title(sprintf('Input: %s', fis.Inputs(i).Name), 'FontSize', 10);
        grid on;
    end
    % Row 2: Output MFs
    for i = 1:3
        subplot(4,3,3+i);
        plotmf(fis, 'output', i);
        title(sprintf('Output: %s', fis.Outputs(i).Name), 'FontSize', 10);
        grid on;
    end
    % Row 3-4: Predicted vs Ideal
    vars = {'Heater', 'Fan', 'Light'};
    preds = {pred_heater, pred_fan, pred_light};
    ideals = {data.heater, data.fan_speed, data.light_brightness};
    for i = 1:3
        subplot(4,3,6+i);
        scatter(ideals{i}, preds{i}, 12, 'filled', ...
                'MarkerFaceAlpha', 0.35);
        hold on;
        plot([0 100], [0 100], 'r--', 'LineWidth', 1);
        xlabel(sprintf('Ideal %s (%%)', vars{i}));
        ylabel(sprintf('Predicted %s (%%)', vars{i}));
        title(sprintf('%s (MAE=%.1f%%)', vars{i}, ...
            mean(abs(preds{i} - ideals{i}))));
        axis([0 100 0 100]); axis square; grid on;
    end
    saveas(fig1, 'data/fig_fis_design.png');
    fprintf('Saved: data/fig_fis_design.png\n');

    % ── FIGURE 2: Control surfaces ────────────────────────────────────────
    fig2 = figure('Name', 'FLC: Control Surfaces', ...
                  'Position', [50 50 1400 750]);
    [T, L] = meshgrid(linspace(10, 38, 40), linspace(0, 1000, 40));
    out = evalfis(fis, [T(:), L(:), 12*ones(numel(T),1)]);
    subplot(2,3,1);
    surf(T, L, reshape(out(:,1),size(T)), 'EdgeColor', 'none');
    xlabel('Temp (C)'); ylabel('Light (lux)'); zlabel('Heater (%)');
    title('Heater vs Temp×Light'); view(135, 30);

    subplot(2,3,2);
    surf(T, L, reshape(out(:,2),size(T)), 'EdgeColor', 'none');
    xlabel('Temp (C)'); ylabel('Light (lux)'); zlabel('Fan (%)');
    title('Fan vs Temp×Light'); view(135, 30);

    subplot(2,3,3);
    surf(T, L, reshape(out(:,3),size(T)), 'EdgeColor', 'none');
    xlabel('Temp (C)'); ylabel('Light (lux)'); zlabel('Light (%)');
    title('Light vs Temp×Light'); view(135, 30);

    [T2, Tm] = meshgrid(linspace(10, 38, 40), linspace(0, 24, 40));
    out2 = evalfis(fis, [T2(:), 300*ones(numel(T2),1), Tm(:)]);
    Lt2 = reshape(out2(:,3), size(T2));
    subplot(2,3,4);
    surf(T2, Tm, Lt2, 'EdgeColor', 'none');
    xlabel('Temp (C)'); ylabel('Time (h)'); zlabel('Light (%)');
    title('Light vs Temp×Time'); view(135, 30);

    [L3, Tm3] = meshgrid(linspace(0, 1000, 40), linspace(0, 24, 40));
    out3 = evalfis(fis, [22*ones(numel(L3),1), L3(:), Tm3(:)]);
    Lt3 = reshape(out3(:,3), size(L3));
    subplot(2,3,5);
    surf(L3, Tm3, Lt3, 'EdgeColor', 'none');
    xlabel('Light (lux)'); ylabel('Time (h)'); zlabel('Light (%)');
    title('Light vs Light×Time'); view(135, 30);

    % Rule viewer (top 2 rules)
    subplot(2,3,6);
    text(0.05, 0.95, sprintf(['FIS: %s\nInputs: %d | Outputs: %d | Rules: %d\n', ...
        'AndMethod: %s | Defuzz: %s\n', ...
        'MSE Heater=%.2f  Fan=%.2f  Light=%.2f'], ...
        fis.Name, numel(fis.Inputs), numel(fis.Outputs), numel(fis.Rules), ...
        fis.AndMethod, fis.DefuzzificationMethod, ...
        mse_heater, mse_fan, mse_light), ...
        'Units', 'normalized', 'FontSize', 11, 'VerticalAlignment', 'top');
    axis off; title('Performance Summary');
    saveas(fig2, 'data/fig_control_surfaces.png');
    fprintf('Saved: data/fig_control_surfaces.png\n');

    % ── Return results ────────────────────────────────────────────────────
    results = struct();
    results.fis = fis;
    results.mse = struct('heater', mse_heater, 'fan', mse_fan, ...
                         'light', mse_light, 'total', mse_total);
    results.mae = struct('heater', mae_heater, 'fan', mae_fan, ...
                         'light', mae_light, 'total', mae_total);
    results.predictions = struct('heater', pred_heater, 'fan', pred_fan, ...
                                 'light', pred_light);

    save('data/flc_results.mat', 'results');
    fprintf('\nResults saved to data/flc_results.mat\n');
    fprintf('========== TASK 2A COMPLETE ==========\n');
end
