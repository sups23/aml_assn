function y = sphere(x)
% SPHERE CEC 2005 Sphere function (unimodal)
%   f(x) = sum(x_i^2)
%   Search space: x_i in [-100, 100]
%   Global minimum: f(x*) = 0 at x* = (0,0,...,0)
%
% Usage: y = sphere(x) where x is a row vector of dimension D.
    y = sum(x.^2);
end
