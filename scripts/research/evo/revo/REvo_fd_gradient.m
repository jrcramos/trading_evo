function [g, h_diag, f0] = REvo_fd_gradient(fun, x, step, varargin)
%REVO_FD_GRADIENT  Central finite-difference gradient of a batched objective.
%
%   g = REvo_fd_gradient(fun, x) estimates the gradient of fun at the point
%   x ([dim x 1]) with central differences. All 2*dim perturbed points are
%   sent to fun in ONE call, fun([dim x 2*dim]), so an objective that
%   evaluates its columns with parfor computes the gradient in parallel.
%
%   g = REvo_fd_gradient(fun, x, step, arg1, arg2, ...) uses the step
%   h_k = step * (|x_k| + 1) (default step = 1e-5) and forwards arg1, ...
%   to fun.
%
%   [g, h_diag, f0] = REvo_fd_gradient(...) also returns the diagonal of
%   the Hessian and f0 = fun(x), at the cost of one extra evaluation.
%   abs(h_diag) is a cheap diagonal Fisher-information proxy.
%
%   Use it as REvo's gradient in either of two ways:
%       REvo(@my_obj, 'fd', x0, lb, ub, opts, arg1, arg2)
%       grad = @(x, varargin) REvo_fd_gradient(@my_obj, x, 1e-4, varargin{:});
%       REvo(@my_obj, grad, x0, lb, ub, opts, arg1, arg2)
%
%   g and h_diag are [dim x 1]. Points are not clipped to bounds.
%
%   See also REvo.

if nargin < 3 || isempty(step), step = 1e-5; end
x = x(:);
dim = numel(x);
h = step .* (abs(x) + 1);

X = [x + diag(h), x - diag(h)];   % column k (k <= dim) moves only x_k
if nargout > 1, X = [X, x]; end
f = fun(X, varargin{:});
f = f(:);

f_plus  = f(1:dim);
f_minus = f(dim+1:2*dim);
g = (f_plus - f_minus) ./ (2*h);

if nargout > 1
    f0 = f(end);
    h_diag = (f_plus - 2*f0 + f_minus) ./ h.^2;
end
end
