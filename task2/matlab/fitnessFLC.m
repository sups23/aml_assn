function mse = fitnessFLC(genes, eval_inputs, eval_targets)
% FITNESSFLC Compute MSE fitness for GA optimization of FLC
%
% Builds FIS from genes, evaluates on test inputs, computes MSE against
% ideal comfort targets.
%
% Args:
%   genes:        51-element gene vector
%   eval_inputs:  Nx3 matrix [temperature, light_level, time_of_day]
%   eval_targets: Nx3 matrix [ideal_heater, ideal_fan, ideal_light]
% Returns:
%   mse:          scalar mean squared error (lower is better)

    persistent call_count;
    if isempty(call_count), call_count = 0; end
    call_count = call_count + 1;

    % Repair monotonicity
    genes = repairGenes(genes);

    % Build FIS and evaluate
    try
        fis = build_smart_home_flc(genes);
        pred = evalfis(fis, eval_inputs);
    catch
        % Invalid FIS → heavy penalty
        mse = 1e6;
        return;
    end

    % Mean squared error across all 3 outputs
    errors = (pred - eval_targets).^2;
    mse = mean(errors(:));

    % Occasional progress report
    if mod(call_count, 200) == 0
        fprintf('  [GA eval %d] MSE = %.4f\n', call_count, mse);
    end
end
