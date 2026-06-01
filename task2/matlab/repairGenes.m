function genes = repairGenes(genes)
% REPAIRGENES Enforce monotonicity constraints on MF boundary genes
%
% Ensures that membership function boundary points are in ascending
% order so the FIS remains valid. Applied after crossover and mutation.
%
% Args:
%   genes: 51-element gene vector (may violate ordering)
% Returns:
%   genes: repaired vector with enforced monotonicity

    % ── Temperature MFs ───────────────────────────────────────────────────
    % Cold: trapmf(10,10,g1,g2)  |  Cool: trimf(g3,g4,g5)  |
    % Comfortable: trimf(g6,g7,g8)  |  Warm: trimf(g9,g10,g11)  |
    % Hot: trapmf(g12,g13,38,38)
    genes(1)  = max(10, min(genes(1), genes(2)));          % Cold right1
    genes(2)  = max(genes(1), min(genes(2), 22));           % Cold right2
    genes(3)  = max(genes(1), min(genes(3), genes(4)));     % Cool left
    genes(4)  = max(genes(3), min(genes(4), genes(5)));     % Cool peak
    genes(5)  = max(genes(4), min(genes(5), 28));           % Cool right
    genes(6)  = max(genes(3), min(genes(6), genes(7)));     % Comfortable left
    genes(7)  = max(genes(6), min(genes(7), genes(8)));     % Comfortable peak
    genes(8)  = max(genes(7), min(genes(8), 30));           % Comfortable right
    genes(9)  = max(genes(6), min(genes(9), genes(10)));    % Warm left
    genes(10) = max(genes(9), min(genes(10), genes(11)));   % Warm peak
    genes(11) = max(genes(10), min(genes(11), 36));         % Warm right
    genes(12) = max(genes(9), min(genes(12), genes(13)));   % Hot left1
    genes(13) = max(genes(12), min(genes(13), 38));         % Hot left2

    % ── Light Level MFs ───────────────────────────────────────────────────
    % Dark: trapmf(0,0,g14,g15) | Dim: trimf(g16,g17,g18) |
    % Bright: trapmf(g19,g20,1000,1000)
    genes(14) = max(0, min(genes(14), genes(15)));
    genes(15) = max(genes(14), min(genes(15), 350));
    genes(16) = max(genes(14), min(genes(16), genes(17)));
    genes(17) = max(genes(16), min(genes(17), genes(18)));
    genes(18) = max(genes(17), min(genes(18), 700));
    genes(19) = max(genes(16), min(genes(19), genes(20)));
    genes(20) = max(genes(19), min(genes(20), 1000));

    % ── Time of Day MFs ───────────────────────────────────────────────────
    % Night: trapmf(0,0,g21,g22) | Day: trimf(g23,g24,g25) |
    % Evening: trapmf(g26,g27,24,24)
    genes(21) = max(0, min(genes(21), genes(22)));
    genes(22) = max(genes(21), min(genes(22), 10));
    genes(23) = max(genes(21), min(genes(23), genes(24)));
    genes(24) = max(genes(23), min(genes(24), genes(25)));
    genes(25) = max(genes(24), min(genes(25), 20));
    genes(26) = max(genes(23), min(genes(26), genes(27)));
    genes(27) = max(genes(26), min(genes(27), 24));

    % ── Heater MFs ────────────────────────────────────────────────────────
    % Off: trapmf(0,0,g28,g29) | Low: trimf(g30,g31,g32) |
    % High: trapmf(g33,g34,100,100)
    genes(28) = max(0, min(genes(28), genes(29)));
    genes(29) = max(genes(28), min(genes(29), 30));
    genes(30) = max(genes(28), min(genes(30), genes(31)));
    genes(31) = max(genes(30), min(genes(31), genes(32)));
    genes(32) = max(genes(31), min(genes(32), 70));
    genes(33) = max(genes(30), min(genes(33), genes(34)));
    genes(34) = max(genes(33), min(genes(34), 100));

    % ── Fan MFs ───────────────────────────────────────────────────────────
    % Off: trapmf(0,0,g35,g36) | Low: trimf(g37,g38,g39) |
    % High: trapmf(g40,g41,100,100)
    genes(35) = max(0, min(genes(35), genes(36)));
    genes(36) = max(genes(35), min(genes(36), 30));
    genes(37) = max(genes(35), min(genes(37), genes(38)));
    genes(38) = max(genes(37), min(genes(38), genes(39)));
    genes(39) = max(genes(38), min(genes(39), 70));
    genes(40) = max(genes(37), min(genes(40), genes(41)));
    genes(41) = max(genes(40), min(genes(41), 100));

    % ── Light Brightness MFs ──────────────────────────────────────────────
    % Off: trapmf(0,0,g42,g43) | Dim: trimf(g44,g45,g46) |
    % Medium: trimf(g47,g48,g49) | Bright: trapmf(g50,g51,100,100)
    genes(42) = max(0, min(genes(42), genes(43)));
    genes(43) = max(genes(42), min(genes(43), 25));
    genes(44) = max(genes(42), min(genes(44), genes(45)));
    genes(45) = max(genes(44), min(genes(45), genes(46)));
    genes(46) = max(genes(45), min(genes(46), 60));
    genes(47) = max(genes(44), min(genes(47), genes(48)));
    genes(48) = max(genes(47), min(genes(48), genes(49)));
    genes(49) = max(genes(48), min(genes(49), 90));
    genes(50) = max(genes(47), min(genes(50), genes(51)));
    genes(51) = max(genes(50), min(genes(51), 100));
end
