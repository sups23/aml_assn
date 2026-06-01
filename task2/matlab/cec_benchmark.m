function cec_results = cec_benchmark(n_runs)
% CEC_BENCHMARK Task 2C: Compare GA vs PSO on CEC 2005 functions
%
% Tests GA (ga) and PSO (particleswarm) on Sphere and Rastrigin
% functions at D=2 and D=10 dimensions. Each configuration runs
% n_runs independent trials with equal evaluation budgets.
%
% Args:
%   n_runs: number of independent runs per config (default: 15)
% Returns:
%   cec_results: struct array with summary statistics per experiment

    if nargin < 1, n_runs = 15; end

    fprintf('========== TASK 2C: CEC 2005 Benchmark ==========\n');
    fprintf('Comparing GA vs PSO: 4 configs x %d runs = %d trials\n', ...
        n_runs, 8 * n_runs);

    % ── Experiment configurations ─────────────────────────────────────────
    configs = {
        struct('name','Sphere D=2  GA',  'fcn',@sphere,    'D',2,  'algo','GA',  'lb',-100,  'ub',100);
        struct('name','Sphere D=2  PSO', 'fcn',@sphere,    'D',2,  'algo','PSO', 'lb',-100,  'ub',100);
        struct('name','Sphere D=10 GA',  'fcn',@sphere,    'D',10, 'algo','GA',  'lb',-100,  'ub',100);
        struct('name','Sphere D=10 PSO', 'fcn',@sphere,    'D',10, 'algo','PSO', 'lb',-100,  'ub',100);
        struct('name','Rastrigin D=2  GA',  'fcn',@rastrigin,'D',2,  'algo','GA','lb',-5.12,'ub',5.12);
        struct('name','Rastrigin D=2  PSO', 'fcn',@rastrigin,'D',2,  'algo','PSO','lb',-5.12,'ub',5.12);
        struct('name','Rastrigin D=10 GA',  'fcn',@rastrigin,'D',10, 'algo','GA','lb',-5.12,'ub',5.12);
        struct('name','Rastrigin D=10 PSO', 'fcn',@rastrigin,'D',10, 'algo','PSO','lb',-5.12,'ub',5.12);
    };

    n_configs = length(configs);
    cec_results = struct();

    % Common parameters (equal budget: pop*gen = 200*50 = 10,000 evals)
    pop_size = 50;
    max_iter = 200;

    % Suppress solver output during batch runs
    ga_opts = optimoptions('ga', ...
        'PopulationSize', pop_size, ...
        'MaxGenerations', max_iter, ...
        'Display', 'off', ...
        'FunctionTolerance', 1e-12);

    pso_opts = optimoptions('particleswarm', ...
        'SwarmSize', pop_size, ...
        'MaxIterations', max_iter, ...
        'Display', 'off', ...
        'FunctionTolerance', 1e-12);

    for c = 1:n_configs
        cfg = configs{c};
        fprintf('\n--- %s ---\n', cfg.name);

        lb_vec = repmat(cfg.lb, 1, cfg.D);
        ub_vec = repmat(cfg.ub, 1, cfg.D);

        fitness_vals = zeros(n_runs, 1);
        runtimes = zeros(n_runs, 1);
        convergence_vals = nan(n_runs, max_iter + 1);
        current_trace = nan(1, max_iter + 1);

        for run = 1:n_runs
            current_trace = nan(1, max_iter + 1);
            tic;
            if strcmp(cfg.algo, 'GA')
                run_opts = optimoptions(ga_opts, 'OutputFcn', @recordGA);
                [~, fval] = ga(cfg.fcn, cfg.D, [], [], [], [], ...
                               lb_vec, ub_vec, [], run_opts);
            else
                run_opts = optimoptions(pso_opts, 'OutputFcn', @recordPSO);
                [~, fval] = particleswarm(cfg.fcn, cfg.D, ...
                                lb_vec, ub_vec, run_opts);
            end
            runtimes(run) = toc;
            fitness_vals(run) = fval;
            if all(isnan(current_trace))
                current_trace(end) = fval;
            end
            convergence_vals(run,:) = current_trace;
            fprintf('  Run %2d: %.6f  (%.2fs)\n', run, fval, runtimes(run));
        end

        % Compute statistics
        cec_results(c).name = cfg.name;
        cec_results(c).function = func2str(cfg.fcn);
        cec_results(c).D = cfg.D;
        cec_results(c).algorithm = cfg.algo;
        cec_results(c).mean_fitness = mean(fitness_vals);
        cec_results(c).std_fitness = std(fitness_vals);
        cec_results(c).best = min(fitness_vals);
        cec_results(c).worst = max(fitness_vals);
        cec_results(c).median = median(fitness_vals);
        cec_results(c).mean_runtime = mean(runtimes);
        cec_results(c).all_fitness = fitness_vals;
        cec_results(c).all_runtimes = runtimes;
        cec_results(c).convergence = convergence_vals;
    end

    % ── Print summary table ───────────────────────────────────────────────
    fprintf('\n\n========== CEC 2005 SUMMARY ==========\n');
    fprintf('%-24s %10s %10s %10s %10s %8s\n', ...
        'Experiment', 'Mean', 'Std', 'Best', 'Worst', 'Time(s)');
    fprintf('%s\n', repmat('-', 1, 78));
    for c = 1:n_configs
        r = cec_results(c);
        fprintf('%-24s %10.4f %10.4f %10.4f %10.4f %8.3f\n', ...
            r.name, r.mean_fitness, r.std_fitness, r.best, r.worst, r.mean_runtime);
    end

    % ── Save ──────────────────────────────────────────────────────────────
    save('data/cec_results.mat', 'cec_results');
    fprintf('\nResults saved to data/cec_results.mat\n');

    % ── Single figure: box plots + bar chart ─────────────────────────────
    fig = figure('Name', 'CEC 2005 Results', 'Position', [50 50 1400 900]);

    % --- Top row: box plots (Sphere, Rastrigin) ---
    for side = 1:2
        idx_range = (side-1)*4 + (1:4);  % 1:4 then 5:8
        subplot(2,2,side);
        drawBoxPlot(cec_results(idx_range));
        if side == 1
            title('Sphere Function');
        else
            title('Rastrigin Function');
        end
        ylabel('Fitness'); grid on;
    end

    % --- Bottom row: bar chart with error bars ---
    subplot(2,2,3:4);
    means = [cec_results.mean_fitness];
    stds = [cec_results.std_fitness];
    names = {cec_results.name};
    b = bar(means);
    hold on;
    errorbar(1:n_configs, means, stds, 'k.', 'LineWidth', 1.5);
    set(gca, 'XTickLabel', names, 'XTickLabelRotation', 30);
    ylabel('Mean Fitness'); title('CEC 2005: GA vs PSO (15 runs, mean±std)');
    grid on;

    saveas(fig, 'data/fig_cec_results.png');
    fprintf('Saved: data/fig_cec_results.png\n');

    % ── Second figure: mean convergence traces ────────────────────────────
    fig2 = figure('Name', 'CEC 2005 Convergence', 'Position', [80 80 1300 850]);
    drawConvergencePlots(cec_results);
    saveas(fig2, 'data/fig_cec_convergence.png');
    fprintf('Saved: data/fig_cec_convergence.png\n');

    fprintf('========== TASK 2C COMPLETE ==========\n');

    function [state, options, optchanged] = recordGA(options, state, flag)
        optchanged = false;
        if strcmp(flag, 'init') || strcmp(flag, 'iter') || strcmp(flag, 'done')
            idx = min(state.Generation + 1, numel(current_trace));
            if isfield(state, 'Best') && ~isempty(state.Best)
                current_trace(idx) = min(state.Best);
            end
        end
    end

    function stop = recordPSO(optimValues, state)
        stop = false;
        if strcmp(state, 'init') || strcmp(state, 'iter') || strcmp(state, 'done')
            idx = min(optimValues.iteration + 1, numel(current_trace));
            if isfield(optimValues, 'bestfval')
                current_trace(idx) = optimValues.bestfval;
            end
        end
    end
end


function drawBoxPlot(results)
    % Draw box plot using only base MATLAB (fill + plot — no toolbox)
    n = length(results);
    for i = 1:n
        d = sort(results(i).all_fitness);
        q1 = prctile(d, 25); q2 = prctile(d, 50); q3 = prctile(d, 75);
        iqr_val = q3 - q1;
        wlo = max(min(d), q1 - 1.5*iqr_val);
        whi = min(max(d), q3 + 1.5*iqr_val);
        outliers = d(d < wlo | d > whi);
        bw = 0.35;
        fill([i-bw i+bw i+bw i-bw], [q1 q1 q3 q3], [0.6 0.8 1], ...
             'EdgeColor', 'k', 'LineWidth', 1);
        line([i-bw i+bw], [q2 q2], 'Color', 'r', 'LineWidth', 1.5);
        line([i i], [q3 whi], 'Color', 'k', 'LineWidth', 1);
        line([i i], [q1 wlo], 'Color', 'k', 'LineWidth', 1);
        line([i-0.15 i+0.15], [whi whi], 'Color', 'k', 'LineWidth', 0.5);
        line([i-0.15 i+0.15], [wlo wlo], 'Color', 'k', 'LineWidth', 0.5);
        if ~isempty(outliers)
            line(repmat(i, length(outliers), 1), outliers, ...
                 'LineStyle', 'none', 'Marker', '.', ...
                 'Color', 'k', 'MarkerSize', 6);
        end
    end
    set(gca, 'XTick', 1:n, 'XTickLabel', {results.name}, ...
             'XTickLabelRotation', 15);
end


function drawConvergencePlots(results)
    pairs = {[1 2], [3 4], [5 6], [7 8]};
    titles = {'Sphere D=2', 'Sphere D=10', 'Rastrigin D=2', 'Rastrigin D=10'};
    colors = [0.00 0.45 0.74; 0.85 0.33 0.10];

    for p = 1:length(pairs)
        subplot(2, 2, p); hold on;
        pair = pairs{p};
        for j = 1:length(pair)
            r = results(pair(j));
            trace = meanTrace(r.convergence);
            valid = ~isnan(trace);
            x = find(valid) - 1;
            y = max(trace(valid), realmin);
            plot(x, y, 'LineWidth', 1.8, 'Color', colors(j,:), ...
                 'DisplayName', r.algorithm);
        end
        set(gca, 'YScale', 'log');
        xlabel('Generation / iteration');
        ylabel('Best fitness (log scale)');
        title(titles{p});
        grid on; legend('Location', 'best');
    end
end


function m = meanTrace(traces)
    m = nan(1, size(traces, 2));
    for col = 1:size(traces, 2)
        vals = traces(:, col);
        vals = vals(~isnan(vals));
        if ~isempty(vals)
            m(col) = mean(vals);
        end
    end
end
