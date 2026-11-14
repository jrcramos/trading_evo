function evo_inputs_score(which)
% EVO_INPUTS_SCORE  Scores of every restart's final leader of run_evo_inputs_test.m on train, validation and test years
% (evo_fair_scores.m: growth minus the better of 1x hold and a constant position of the same average size, minus the margin and
% the drawdown cost), with the share of the contributions that sits on the new inputs. One row per restart in
% _work/evo/runs/x_inputs_scores.csv (crypto) or x_inputs_scores_stocks.csv. Test years are also scored one by one
% (x_inputs_scores_<which>_by_year.csv: excess = log growth minus the better of hold and the same-size hold, per calendar year).
root = fileparts(mfilename('fullpath')); addpath(root);
work = fullfile(root, '..', '_work', 'evo');
if nargin < 1 || isempty(which), which = 'crypto'; end
[sets, assets, data_dir, tag0] = evo_inputs_plan(which);
rows = {}; yrows = {};
for a = 1:numel(assets)
    for s = 1:size(sets, 1)
        tag = sprintf('%s_%s_%s', tag0, sets{s, 1}, assets{a});
        f = fullfile(work, 'runs', [tag '_leaders.mat']);
        if ~isfile(f), continue; end
        S = load(f);
        [D, names] = evo_load(fullfile(work, data_dir), sets{s, 2});
        D = evo_prepare(D, S.cfg);
        d = D(strcmp({D.asset}, assets{a}));
        F = numel(names);
        im = startsWith(names, 'mkt_'); ip = startsWith(names, 'pos_');
        ig = [startsWith(names, 'ast_'); startsWith(names, 'cal_'); startsWith(names, 'xm_')];
        rs = unique(S.T.restart)';
        for k = rs
            j = find(S.T.restart == k, 1, 'last');
            x = S.X(:, j);
            [sc, g, pen] = evo_fair_scores(d, x, S.cfg);
            w = abs(x(1:F));
            [G, P] = evo_returns(d, x, S.cfg);
            m = d.role == 3;
            yr = cellfun(@(z) str2double(z(1:4)), d.dates);
            for y = unique(yr(m))'
                my = m & yr == y; pm = mean(P(my));
                hb = sum(log(max(1 + pm * d.r(my) - d.fund * d.dd(my) * max(pm, 0), 0.01)));
                h1 = sum(log(max(1 + d.r(my), 0.01)));
                yrows(end + 1, :) = {assets{a}, sets{s, 1}, k, y, sum(G(my)), h1, hb, sum(G(my)) - max(h1, hb)}; %#ok<AGROW>
            end
            rows(end + 1, :) = {assets{a}, sets{s, 1}, k, F, sc(1), sc(2), sc(3), 100 * (exp(g(1)) - 1), 100 * (exp(g(2)) - 1), 100 * (exp(g(3)) - 1), ...
                pen(1), pen(2), pen(3), sum(w(im)) / sum(w), sum(w(ip)) / sum(w), sum(w(ig(1, :))) / sum(w), sum(w(ig(2, :))) / sum(w), ...
                sum(w(ig(3, :))) / sum(w), 100 * mean(P(m) ~= 0), mean(abs(P(m)))}; %#ok<AGROW>
        end
    end
end
T = cell2table(rows, 'VariableNames', {'asset', 'inputs', 'restart', 'n_inputs', 'score_train', 'score_validation', 'score_test', ...
    'growth_train', 'growth_validation', 'growth_test', 'deeper_fall_train', 'deeper_fall_validation', 'deeper_fall_test', ...
    'weight_share_mkt', 'weight_share_pos', 'weight_share_ast', 'weight_share_cal', 'weight_share_xm', 'test_days_in_market_pct', 'test_avg_size'});
sfx = ''; if ~strcmp(which, 'crypto'), sfx = ['_' which]; end
writetable(T, fullfile(work, 'runs', ['x_inputs_scores' sfx '.csv']));
Y = cell2table(yrows, 'VariableNames', {'asset', 'inputs', 'restart', 'year', 'log_growth', 'log_hold', 'log_same_size_hold', 'excess'});
writetable(Y, fullfile(work, 'runs', ['x_inputs_scores_' which '_by_year.csv']));
fprintf('evo_inputs_score: %d rows\n', height(T));
end
