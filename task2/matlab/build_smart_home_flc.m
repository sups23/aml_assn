function fis = build_smart_home_flc(genes)
% BUILD_SMART_HOME_FLC Build Mamdani FIS for intelligent assistive care
%
% Designs a Fuzzy Logic Controller for a disabled resident's living room.
% Controls thermal comfort (heater/fan) and lighting based on sensor inputs.
%
% Inputs (3 antecedents):
%   Temperature  [10, 38] C   — 5 MFs: Cold, Cool, Comfortable, Warm, Hot
%   Light Level  [0, 1000] lux — 3 MFs: Dark, Dim, Bright
%   Time of Day  [0, 24] h    — 3 MFs: Night, Day, Evening
%
% Outputs (3 consequents):
%   Heater Level       [0, 100] % — 3 MFs: Off, Low, High
%   Fan Speed          [0, 100] % — 3 MFs: Off, Low, High
%   Light Brightness   [0, 100] % — 4 MFs: Off, Dim, Medium, Bright
%
% Rule Base: 22 rules (Mamdani, min-max composition, centroid defuzz)
%
% Args:
%   genes: 30-element vector encoding MF boundaries (optional)
%          If empty/omitted, uses default comfort-optimized parameters.
%
% Returns:
%   fis: mamfis object ready for evalfis()

    if nargin < 1 || isempty(genes)
        genes = getDefaultGenes();
    end

    % ── Create Mamdani FIS ──────────────────────────────────────────────
    fis = mamfis('Name', 'AssistiveCareController', ...
                 'AndMethod', 'min', ...
                 'OrMethod', 'max', ...
                 'ImplicationMethod', 'min', ...
                 'AggregationMethod', 'max', ...
                 'DefuzzificationMethod', 'centroid');

    % =====================================================================
    % INPUT 1: Room Temperature [10, 38]
    % =====================================================================
    fis = addInput(fis, [10 38], 'Name', 'Temperature');
    fis = addMF(fis, 'Temperature', 'trapmf', [10 10 genes(1) genes(2)], 'Name', 'Cold');
    fis = addMF(fis, 'Temperature', 'trimf',  [genes(3) genes(4) genes(5)], 'Name', 'Cool');
    fis = addMF(fis, 'Temperature', 'trimf',  [genes(6) genes(7) genes(8)], 'Name', 'Comfortable');
    fis = addMF(fis, 'Temperature', 'trimf',  [genes(9) genes(10) genes(11)], 'Name', 'Warm');
    fis = addMF(fis, 'Temperature', 'trapmf', [genes(12) genes(13) 38 38], 'Name', 'Hot');

    % =====================================================================
    % INPUT 2: Ambient Light Level [0, 1000]
    % =====================================================================
    fis = addInput(fis, [0 1000], 'Name', 'LightLevel');
    fis = addMF(fis, 'LightLevel', 'trapmf', [0 0 genes(14) genes(15)], 'Name', 'Dark');
    fis = addMF(fis, 'LightLevel', 'trimf',  [genes(16) genes(17) genes(18)], 'Name', 'Dim');
    fis = addMF(fis, 'LightLevel', 'trapmf', [genes(19) genes(20) 1000 1000], 'Name', 'Bright');

    % =====================================================================
    % INPUT 3: Time of Day [0, 24]
    % =====================================================================
    fis = addInput(fis, [0 24], 'Name', 'TimeOfDay');
    fis = addMF(fis, 'TimeOfDay', 'trapmf', [0 0 genes(21) genes(22)], 'Name', 'Night');
    fis = addMF(fis, 'TimeOfDay', 'trimf',  [genes(23) genes(24) genes(25)], 'Name', 'Day');
    fis = addMF(fis, 'TimeOfDay', 'trapmf', [genes(26) genes(27) 24 24], 'Name', 'Evening');

    % =====================================================================
    % OUTPUT 1: Heater Level [0, 100]
    % =====================================================================
    fis = addOutput(fis, [0 100], 'Name', 'Heater');
    fis = addMF(fis, 'Heater', 'trapmf', [0 0 genes(28) genes(29)], 'Name', 'Off');
    fis = addMF(fis, 'Heater', 'trimf',  [genes(30) genes(31) genes(32)], 'Name', 'Low');
    fis = addMF(fis, 'Heater', 'trapmf', [genes(33) genes(34) 100 100], 'Name', 'High');

    % =====================================================================
    % OUTPUT 2: Fan Speed [0, 100]
    % =====================================================================
    fis = addOutput(fis, [0 100], 'Name', 'Fan');
    fis = addMF(fis, 'Fan', 'trapmf', [0 0 genes(35) genes(36)], 'Name', 'Off');
    fis = addMF(fis, 'Fan', 'trimf',  [genes(37) genes(38) genes(39)], 'Name', 'Low');
    fis = addMF(fis, 'Fan', 'trapmf', [genes(40) genes(41) 100 100], 'Name', 'High');

    % =====================================================================
    % OUTPUT 3: Light Brightness [0, 100]
    % =====================================================================
    fis = addOutput(fis, [0 100], 'Name', 'Light');
    fis = addMF(fis, 'Light', 'trapmf', [0 0 genes(42) genes(43)], 'Name', 'Off');
    fis = addMF(fis, 'Light', 'trimf',  [genes(44) genes(45) genes(46)], 'Name', 'Dim');
    fis = addMF(fis, 'Light', 'trimf',  [genes(47) genes(48) genes(49)], 'Name', 'Medium');
    fis = addMF(fis, 'Light', 'trapmf', [genes(50) genes(51) 100 100], 'Name', 'Bright');

    % =====================================================================
    % RULE BASE (22 rules)
    % Format: [In1_MF In2_MF In3_MF Out1_MF Out2_MF Out3_MF Weight Conn]
    %         Conn=1 (AND), Conn=2 (OR). Use 0 for "don't care".
    % MF indices are 1-based.
    % =====================================================================

    % ── Thermal-only rules (lighting don't care) ─────────────────────────
    rules = [
        %  Temp          Light  Time   Heater   Fan    Light  Wt  Conn
        1  0   0       3  1   0   1 1;   % R01: Cold → Heater=High, Fan=Off
        2  0   0       2  1   0   1 1;   % R02: Cool → Heater=Low, Fan=Off
        3  0   0       1  1   0   1 1;   % R03: Comfortable → Heater=Off, Fan=Off
        4  0   0       1  2   0   1 1;   % R04: Warm → Fan=Low, Heater=Off
        5  0   0       1  3   0   1 1;   % R05: Hot → Fan=High, Heater=Off
    ];

    % ── Lighting rules (temperature don't care) ───────────────────────────
    rules = [rules;
        %  Temp   Light  Time     Heater  Fan   Light    Wt  Conn
        0       1      1        0       0     2       1 1;   % R06: Dark + Night → Light=Dim (safety)
        0       1      2        0       0     4       1 1;   % R07: Dark + Day → Light=Bright
        0       1      3        0       0     4       1 1;   % R08: Dark + Evening → Light=Bright
        0       2      1        0       0     1       1 1;   % R09: Dim + Night → Light=Off
        0       2      2        0       0     3       1 1;   % R10: Dim + Day → Light=Medium
        0       2      3        0       0     3       1 1;   % R11: Dim + Evening → Light=Medium
        0       3      1        0       0     1       1 1;   % R12: Bright + Night → Light=Off
        0       3      2        0       0     1       1 1;   % R13: Bright + Day → Light=Off (use daylight)
        0       3      3        0       0     2       1 1;   % R14: Bright + Evening → Light=Dim
    ];

    % ── Combined comfort rules ────────────────────────────────────────────
    rules = [rules;
        %  Temp     Light  Time     Heater  Fan   Light    Wt  Conn
        3         0      1        1       1     1       1 1;   % R15: Comfortable+Night → all off
        1         0      1        3       1     1       1 1;   % R16: Cold+Night → Heater=High, else off
        5         0      2        1       3     2       1 1;   % R17: Hot+Day → Fan=High, Light=Dim
        4         3      2        1       2     1       1 1;   % R18: Warm+Bright+Day → Fan=Low, Lights off
        3         2      3        1       1     3       1 1;   % R19: Comfortable+Dim+Evening → Light=Medium
        2         0      3        2       1     3       1 1;   % R20: Cool+Evening → Heater=Low, Light=Medium
        3         1      2        1       1     4       1 1;   % R21: Comfortable+Dark+Day → Light=Bright
        4         0      3        1       2     2       1 1;   % R22: Warm+Evening → Fan=Low, Light=Dim
    ];

    fis = addRule(fis, rules);

    fprintf('FLC built: %d inputs, %d outputs, %d rules\n', ...
        numel(fis.Inputs), numel(fis.Outputs), numel(fis.Rules));
end


function genes = getDefaultGenes()
% GETDEFAULTGENES Return default 51-gene vector for comfort-optimized FLC.
%
% Gene layout (51 real-valued parameters):
%   Temperature MFs (13): Cold right[1-2], Cool[a,b,c], Comfortable[a,b,c],
%                          Warm[a,b,c], Hot left[m1,m2]
%   Light MFs (7):        Dark right[m1,m2], Dim[a,b,c], Bright left[m1,m2]
%   Time MFs (7):         Night right[m1,m2], Day[a,b,c], Evening left[m1,m2]
%   Heater MFs (7):       Off right[m1,m2], Low[a,b,c], High left[m1,m2]
%   Fan MFs (7):          Off right[m1,m2], Low[a,b,c], High left[m1,m2]
%   Light MFs (10):       Off right[m1,m2], Dim[a,b,c], Medium[a,b,c],
%                          Bright left[m1,m2]

    genes = [ ...                                   % 51 elements total
        13, 17, ...                                 % 1-2:   Temperature Cold right
        15, 19, 22, ...                             % 3-5:   Temperature Cool
        20, 22, 25, ...                             % 6-8:   Temperature Comfortable
        23, 27, 31, ...                             % 9-11:  Temperature Warm
        29, 34, ...                                 % 12-13: Temperature Hot left
        120, 220, ...                               % 14-15: Light Dark right
        180, 350, 500, ...                          % 16-18: Light Dim
        480, 720, ...                               % 19-20: Light Bright left
        5.5, 7.5, ...                               % 21-22: Time Night right
        6.5, 12, 18, ...                            % 23-25: Time Day
        19.5, 22, ...                               % 26-27: Time Evening left
        8, 18, ...                                  % 28-29: Heater Off right
        14, 35, 52, ...                             % 30-32: Heater Low
        48, 72, ...                                 % 33-34: Heater High left
        8, 18, ...                                  % 35-36: Fan Off right
        14, 35, 52, ...                             % 37-39: Fan Low
        48, 72, ...                                 % 40-41: Fan High left
        6, 16, ...                                  % 42-43: LightOut Off right
        12, 30, 48, ...                             % 44-46: LightOut Dim
        40, 58, 75, ...                             % 47-49: LightOut Medium
        68, 88 ...                                  % 50-51: LightOut Bright left
    ];
end
