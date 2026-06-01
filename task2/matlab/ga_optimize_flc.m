function ga_results = ga_optimize_flc(pop_size, n_gen, eval_n)
% GA_OPTIMIZE_FLC Task 2B: Optimize FLC membership functions using GA
%
% Uses MATLAB's Global Optimization Toolbox ga() to tune the 51 MF
% boundary parameters of the Assistive Care FLC for minimum MSE
% against ideal comfort targets.
%
% Args:
%   pop_size: population size (default: 50)
%   n_gen:    max generations (default: 100)
%   eval_n:   evaluation samples from dataset (default: 400)
% Returns:
%   ga_results: struct with baseline MSE, optimized MSE, best genes,
%               convergence history, and optimized FIS.

    if nargin < 1, pop_size = 50; end
    if nargin < 2, n_gen = 100; end
    if nargin < 3, eval_n = 400; end

    fprintf('========== TASK 2B: GA Optimization ==========\n');
    fprintf('Population: %d  |  Generations: %d  |  Chromosome: 51 genes\n', ...
        pop_size, n_gen);

    % ── Load dataset ──────────────────────────────────────────────────────
    data_path = 'data/smart_home_data.csv';
    if ~isfile(data_path)
        generate_dataset(600);  % generate more than needed for train+test
    end
    data = readtable(data_path);

    % ── Split: train (eval_n samples) for GA, test (rest) for validation ──
    rng(123);  % reproducible split
    n_total = height(data);
    idx = randperm(n_total);
    train_idx = idx(1:eval_n);
    test_idx = idx(eval_n+1:end);

    train_inputs = [data.temperature(train_idx), ...
                    data.light_level(train_idx), ...
                    data.time_of_day(train_idx)];
    train_targets = [data.heater(train_idx), ...
                     data.fan_speed(train_idx), ...
                     data.light_brightness(train_idx)];

    test_inputs = [data.temperature(test_idx), ...
                   data.light_level(test_idx), ...
                   data.time_of_day(test_idx)];
    test_targets = [data.heater(test_idx), ...
                    data.fan_speed(test_idx), ...
                    data.light_brightness(test_idx)];

    fprintf('Train samples: %d  |  Test samples: %d\n', eval_n, length(test_idx));

    % ── Baseline MSE (default genes) ──────────────────────────────────────
    default_genes = getDefaultGenesFromBuilder();
    fis_default = build_smart_home_flc(default_genes);
    pred_default = evalfis(fis_default, [train_inputs; test_inputs]);
    mse_baseline = mean(((pred_default - [train_targets; test_targets]).^2), 'all');
    fprintf('Baseline MSE: %.6f\n', mse_baseline);

    % ── GA configuration ──────────────────────────────────────────────────
    nvars = 51;
    lb = getLowerBounds();
    ub = getUpperBounds();

    % Fitness function handle (captures train_inputs, train_targets)
    fitfun = @(x) fitnessFLC(x, train_inputs, train_targets);

    options = optimoptions('ga', ...
        'PopulationSize', pop_size, ...
        'MaxGenerations', n_gen, ...
        'MaxStallGenerations', 20, ...
        'CrossoverFraction', 0.8, ...
        'EliteCount', max(2, floor(pop_size * 0.05)), ...
        'FunctionTolerance', 1e-8, ...
        'Display', 'iter', ...
        'PlotFcn', {@gaplotbestf, @gaplotrange}, ...
        'UseParallel', false);

    % ── Run GA ────────────────────────────────────────────────────────────
    fprintf('\nRunning GA...\n');
    t_start = tic;
    [x_opt, fval_opt, exitflag, output] = ...
        ga(fitfun, nvars, [], [], [], [], lb, ub, [], options);
    elapsed = toc(t_start);
    fprintf('\nGA completed in %.1f seconds (exitflag=%d)\n', elapsed, exitflag);

    % ── Evaluate optimized FLC ────────────────────────────────────────────
    x_opt = repairGenes(x_opt);
    fis_opt = build_smart_home_flc(x_opt);
    pred_opt = evalfis(fis_opt, [train_inputs; test_inputs]);
    mse_opt_all = mean(((pred_opt - [train_targets; test_targets]).^2), 'all');

    % Test-set-only MSE
    pred_opt_test = evalfis(fis_opt, test_inputs);
    mse_opt_test = mean(((pred_opt_test - test_targets).^2), 'all');

    improvement = (1 - mse_opt_all / mse_baseline) * 100;
    fprintf('\n=== Optimization Results ===\n');
    fprintf('Baseline MSE:      %.6f\n', mse_baseline);
    fprintf('Optimized MSE:     %.6f (all data)\n', mse_opt_all);
    fprintf('Optimized MSE:     %.6f (test only)\n', mse_opt_test);
    fprintf('Improvement:       %.2f%%\n', improvement);
    fprintf('Generations:       %d\n', output.generations);
    fprintf('Function evals:    %d\n', output.funccount);

    % ── Save results ──────────────────────────────────────────────────────
    ga_results = struct();
    ga_results.default_genes = default_genes;
    ga_results.best_genes = x_opt;
    ga_results.baseline_mse = mse_baseline;
    ga_results.optimized_mse = mse_opt_all;
    ga_results.optimized_mse_test = mse_opt_test;
    ga_results.improvement_pct = improvement;
    ga_results.generations = output.generations;
    ga_results.funccount = output.funccount;
    ga_results.elapsed_sec = elapsed;
    ga_results.pop_size = pop_size;
    ga_results.max_gen = n_gen;

    save('data/ga_results.mat', 'ga_results');

    % ── Save optimized FIS ────────────────────────────────────────────────
    writeFIS(fis_opt, 'data/assistive_care_optimized.fis');
    fprintf('Optimized FIS saved: data/assistive_care_optimized.fis\n');

    % ── Before/After comparison plot ──────────────────────────────────────
    fig = figure('Name', 'GA: Before vs After MFs', 'Position', [100 100 1400 900]);

    % Compare Temperature MFs
    subplot(3,3,1);
    [x, mf] = plotmf(fis_default, 'input', 1);
    plot(x, mf, 'LineStyle', '--', 'LineWidth', 1.2); hold on;
    [x, mf_opt] = plotmf(fis_opt, 'input', 1);
    plot(x, mf_opt, 'LineWidth', 1.5);
    title('Temperature (-- default, - optimized)');
    xlabel('C'); grid on;

    % Compare Light MFs
    subplot(3,3,2);
    [x, mf] = plotmf(fis_default, 'input', 2);
    plot(x, mf, 'LineStyle', '--', 'LineWidth', 1.2); hold on;
    [x, mf_opt] = plotmf(fis_opt, 'input', 2);
    plot(x, mf_opt, 'LineWidth', 1.5);
    title('Light Level'); xlabel('lux'); grid on;

    % Compare Time MFs
    subplot(3,3,3);
    [x, mf] = plotmf(fis_default, 'input', 3);
    plot(x, mf, 'LineStyle', '--', 'LineWidth', 1.2); hold on;
    [x, mf_opt] = plotmf(fis_opt, 'input', 3);
    plot(x, mf_opt, 'LineWidth', 1.5);
    title('Time of Day'); xlabel('hours'); grid on;

    % Compare output MFs
    out_names = {'Heater', 'Fan', 'Light'};
    for i = 1:3
        subplot(3,3,3+i);
        [x, mf] = plotmf(fis_default, 'output', i);
        plot(x, mf, 'LineStyle', '--', 'LineWidth', 1.2); hold on;
        [x, mf_opt] = plotmf(fis_opt, 'output', i);
        plot(x, mf_opt, 'LineWidth', 1.5);
        title(sprintf('%s (-- default, - optimized)', out_names{i}));
        xlabel('%'); grid on;
    end

    % Fitness evolution (GA built-in plot data)
    subplot(3,3,7:9);
    bar([mse_baseline, mse_opt_all]);
    set(gca, 'XTickLabel', {'Baseline', 'Optimized'});
    ylabel('MSE'); title(sprintf('MSE Improvement: %.1f%%', improvement));
    grid on;

    saveas(fig, 'data/fig_ga_before_after.png');
    fprintf('Saved: data/fig_ga_before_after.png\n');

    fprintf('========== TASK 2B COMPLETE ==========\n');
end


function lb = getLowerBounds()
% LOWER BOUNDS for 51 genes (±20% from default for exploration)
    d = getDefaultGenesFromBuilder();
    lb = d * 0.8;
    % Clamp to valid ranges
    lb(1:13) = max(10, lb(1:13));            % Temperature: min 10
    lb(12:13) = max(22, lb(12:13));           % Hot: cannot overlap Comfortable
    lb(14:20) = max(0, lb(14:20));            % Light: min 0
    lb(21:27) = max(0, lb(21:27));            % Time: min 0
    lb(28:41) = max(0, lb(28:41));            % Heater/Fan: min 0
    lb(42:51) = max(0, lb(42:51));            % Light output: min 0
end

function ub = getUpperBounds()
    d = getDefaultGenesFromBuilder();
    ub = d * 1.2;
    % Clamp to valid ranges
    ub(1:13) = min(38, ub(1:13));            % Temperature: max 38
    ub(1:5) = min(24, ub(1:5));               % Cold/Cool: max 24
    ub(6:8) = min(30, ub(6:8));               % Comfortable: max 30
    ub(14:20) = min(1000, ub(14:20));         % Light: max 1000
    ub(21:27) = min(24, ub(21:27));           % Time: max 24
    ub(28:41) = min(100, ub(28:41));          % Heater/Fan: max 100
    ub(42:51) = min(100, ub(42:51));          % Light output: max 100
end

function genes = getDefaultGenesFromBuilder()
% Extract default genes by running build_smart_home_flc without args
    fis_temp = build_smart_home_flc();
    % Reconstruct from default parameters
    genes = [
        13, 17, 15, 19, 22, 20, 22, 25, 23, 27, 31, 29, 34, ...   % Temp (13)
        120, 220, 180, 350, 500, 480, 720, ...                       % Light (7)
        5.5, 7.5, 6.5, 12, 18, 19.5, 22, ...                         % Time (7)
        8, 18, 14, 35, 52, 48, 72, ...                                % Heater (7)
        8, 18, 14, 35, 52, 48, 72, ...                                % Fan (7)
        6, 16, 12, 30, 48, 40, 58, 75, 68, 88, ...                   % Light out (10)
    ];
end
