function fig = REvo_plot(info, n_top)
%REVO_PLOT  Convergence curve and module success chart of a REvo run.
%
%   REvo_plot(info) draws, for the info struct returned by REvo,
%     left:  best objective value against objective evaluations;
%     right: the modules that most often produced a new best point
%            ("memetic polish" is the periodic gradient line search).
%
%   REvo_plot(info, n_top) shows the n_top most successful modules
%   (default 15). fig = REvo_plot(...) returns the figure handle.
%
%   See also REvo.

if nargin < 2 || isempty(n_top), n_top = 15; end

fig = figure('Name', 'REvo run', 'Color', 'w');

subplot(1, 2, 1);
f = info.trace_fmin;
e = info.trace_evals;
if ~isempty(f) && all(f > 0)
    semilogy(e, f, 'LineWidth', 1.5);
else
    plot(e, f, 'LineWidth', 1.5);
end
grid on;
xlabel('objective evaluations');
ylabel('best objective value');
title(sprintf('Convergence (fmin = %.4g)', info.fmin));

subplot(1, 2, 2);
mods = info.hist_imp_mod(:);
if isempty(mods)
    text(0.5, 0.5, 'no improvements recorded', 'HorizontalAlignment', 'center');
    axis off;
    return
end
ids = unique(mods);
counts = arrayfun(@(m) sum(mods == m), ids);
[counts, order] = sort(counts, 'descend');
ids = ids(order);
keep = 1:min(n_top, numel(ids));
ids = ids(keep); counts = counts(keep);

labels = cell(numel(ids), 1);
for i = 1:numel(ids)
    if ids(i) == 0
        labels{i} = 'memetic polish';
    elseif ids(i) == -3
        labels{i} = 'quasi-Newton step';
    else
        labels{i} = sprintf('%d  %s', ids(i), info.module_names{ids(i)});
    end
end

barh(flipud(counts(:)));
set(gca, 'YTick', 1:numel(ids), 'YTickLabel', flipud(labels), 'TickLabelInterpreter', 'none');
xlabel('improvements of the best point');
title('Most successful modules');
grid on;
end
