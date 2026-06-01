function y = rastrigin(x)
% RASTRIGIN CEC 2005 Rastrigin function (multimodal, separable)
%   f(x) = 10*D + sum(x_i^2 - 10*cos(2*pi*x_i))
%   Search space: x_i in [-5.12, 5.12]
%   Global minimum: f(x*) = 0 at x* = (0,0,...,0)
%
% Usage: y = rastrigin(x) where x is a row vector of dimension D.
    D = length(x);
    y = 10 * D + sum(x.^2 - 10 * cos(2 * pi * x));
end
