function data = generate_dataset(n_samples, seed)
% GENERATE_DATASET Generate synthetic smart home data for assistive care
%
% Creates realistic sensor readings and ideal comfort outputs for a
% disabled resident's living room based on human comfort principles:
%   - Thermal comfort zone: 20-24 C
%   - Lighting matches ambient + time-of-day + energy efficiency
%   - Time-of-day patterns: night=quiet/dim, day=active/bright, evening=cozy
%
% Outputs a CSV: smart_home_data.csv
%
% Inputs:
%   n_samples - number of rows to generate (default: 500)
%   seed      - random seed for reproducibility (default: 42)

    if nargin < 1, n_samples = 500; end
    if nargin < 2, seed = 42; end
    rng(seed);

    % ── 1. Generate environmental sensor readings ────────────────────────

    % Time of day: weighted toward waking hours (skewed Beta-like)
    % Most activity 06:00-22:00, less at night
    % Right-skewed toward daytime hours (mean ~0.6, range [0,1])
    time_raw = 1 - rand(n_samples, 1).^0.6;
    time_of_day = time_raw * 24;

    % Temperature: seasonal + time-of-day variation, Normal-ish
    % Mean ~22C, spread ±8C, night cooler, afternoon warmer
    hour_effect = 3 * sin((time_of_day - 6) * pi / 12);  % peak ~15:00, trough ~03:00
    temperature = 22 + hour_effect + randn(n_samples, 1) * 3.5;
    temperature = max(10, min(38, temperature));  % clip realistic range

    % Humidity: inversely correlated with temperature (colder=damper)
    humidity = 55 - (temperature - 22) * 1.5 + randn(n_samples, 1) * 8;
    humidity = max(20, min(95, humidity));

    % Ambient light: sinusoidal (daylight cycle) + weather noise
    daylight = max(0, 800 * sin((time_of_day - 6) * pi / 14));  % sunrise ~6, sunset ~20
    cloud_cover = rand(n_samples, 1);
    light_level = daylight .* (1 - 0.6 * cloud_cover) + randn(n_samples, 1) * 30;
    light_level = max(0, min(1000, light_level));

    % User activity level (PIR motion sensor simulation)
    % Active during day, low at night, random bursts
    base_activity = max(0, 60 * sin((time_of_day - 6) * pi / 13));
    activity = base_activity + randn(n_samples, 1) * 15;
    activity = max(0, min(100, activity));
    % Night penalty: minimal activity during sleep hours
    night_mask = (time_of_day < 6) | (time_of_day > 23);
    activity(night_mask) = activity(night_mask) * 0.15;

    % ── 2. Compute ideal comfort outputs ─────────────────────────────────

    heater = zeros(n_samples, 1);
    fan_speed = zeros(n_samples, 1);
    light_brightness = zeros(n_samples, 1);

    for i = 1:n_samples
        T = temperature(i);
        L = light_level(i);
        t = time_of_day(i);
        act = activity(i);

        % --- Ideal Heater Level ---
        % Heat when cold, stronger for colder temps
        if T < 16
            heater(i) = 90 + randn * 5;           % very cold → high heat
        elseif T < 19
            heater(i) = 60 + randn * 8;           % cold → medium heat
        elseif T < 21
            heater(i) = 30 + randn * 6;           % cool → low heat
        else
            heater(i) = max(0, 5 + randn * 3);    % comfortable → off
        end
        heater(i) = max(0, min(100, heater(i)));

        % --- Ideal Fan Speed ---
        % Cool when hot, proportional to excess temperature
        if T > 30
            fan_speed(i) = 85 + randn * 5;        % very hot → high fan
        elseif T > 27
            fan_speed(i) = 55 + randn * 8;        % hot → medium fan
        elseif T > 24
            fan_speed(i) = 25 + randn * 6;        % warm → low fan
        else
            fan_speed(i) = max(0, 3 + randn * 3); % comfortable → off
        end
        fan_speed(i) = max(0, min(100, fan_speed(i)));

        % Cross-inhibition: heater and fan shouldn't both be high
        if heater(i) > 20, fan_speed(i) = max(0, fan_speed(i) - 15); end
        if fan_speed(i) > 20, heater(i) = max(0, heater(i) - 15); end

        % --- Ideal Light Brightness ---
        % Based on ambient light + time of day + activity
        is_night = (t < 6) || (t > 21);
        is_evening = (t >= 18) && (t <= 21);
        is_day = ~is_night && ~is_evening;

        if is_night
            if act > 20
                light_brightness(i) = 30 + randn * 5;   % active at night → dim safety light
            else
                light_brightness(i) = max(0, 5 + randn * 3);  % sleeping → off
            end
        elseif is_day
            if L < 150
                light_brightness(i) = 75 + randn * 8;   % dark daytime → bright
            elseif L < 400
                light_brightness(i) = 50 + randn * 8;   % dim → medium
            else
                light_brightness(i) = max(0, 10 + randn * 5); % bright → mostly off
            end
        else  % evening
            if L < 150
                light_brightness(i) = 60 + randn * 8;   % dark evening → medium-bright
            elseif L < 400
                light_brightness(i) = 40 + randn * 6;   % dim → medium-dim
            else
                light_brightness(i) = max(0, 5 + randn * 5); % bright → off
            end
        end
        % Activity boost: active users need more light
        if act > 60 && light_brightness(i) < 40
            light_brightness(i) = light_brightness(i) + 20;
        end
        light_brightness(i) = max(0, min(100, light_brightness(i)));
    end

    % ── 3. Assemble and save ─────────────────────────────────────────────

    % Round for clean output
    temperature = round(temperature, 1);
    humidity = round(humidity, 1);
    light_level = round(light_level, 0);
    time_of_day = round(time_of_day, 2);
    activity = round(activity, 1);
    heater = round(heater, 1);
    fan_speed = round(fan_speed, 1);
    light_brightness = round(light_brightness, 1);

    data = table(temperature, humidity, light_level, time_of_day, activity, ...
                 heater, fan_speed, light_brightness);

    % Save CSV
    writetable(data, 'data/smart_home_data.csv');
    fprintf('Dataset generated: %d rows saved to data/smart_home_data.csv\n', n_samples);

    % ── 4. Print summary stats ───────────────────────────────────────────
    fprintf('\n=== Dataset Summary ===\n');
    fprintf('Temperature:  mean=%.1f C,  range=[%.1f, %.1f]\n', ...
        mean(temperature), min(temperature), max(temperature));
    fprintf('Humidity:     mean=%.1f %%,  range=[%.1f, %.1f]\n', ...
        mean(humidity), min(humidity), max(humidity));
    fprintf('Light Level:  mean=%.0f lux, range=[%.0f, %.0f]\n', ...
        mean(light_level), min(light_level), max(light_level));
    fprintf('Time of Day:  mean=%.1f h\n', mean(time_of_day));
    fprintf('Activity:     mean=%.1f\n', mean(activity));
    fprintf('Heater:       mean=%.1f%%, fan=%.1f%%, light=%.1f%%\n', ...
        mean(heater), mean(fan_speed), mean(light_brightness));
end
