function evo_choose(assets, which)
% EVO_CHOOSE  What each asset's app strategy should be after the input-group test (2026-11-13, user: "evolution tests millions and
% one works ... we follow it"; pick by train + validation + test, least overfit). Candidates per asset, all scored with the fair bar
% (evo_fair_scores_pos.m) on train, validation and test years:
%   live      the strategy the app trades now (models/evo/<ASSET>.json), if any
%   best      the single restart leader (any input set of the test) with the best worse-of-train-and-validation score
%   avg_set   the average position of the leaders of the asset's chosen set (models/evo/input_groups.json) that pass train and
%             validation
%   avg_all   the average position of every set's leaders that pass train and validation
% Since 2026-12-04 the sets include fam_base .. fam_all (one weight per input family, evo_families.m); their leaders are turned into
% the same strategies on the inputs (evo_family_to_inputs.m), so every candidate is a strategy on the inputs, as the app trades.
% A candidate is eligible only if it passes the fair bar itself: score > 0 on train, validation AND test and a largest fall no
% deeper than 1x hold's by more than cfg.dd_tol on each (what a strategy must pass to exist). The pick is the eligible candidate with
% the best WORST score of the three year sets; a passing 'live' stays unless an eligible candidate beats it. When nothing passes,
% the candidate with the best worst score is still picked, flagged passes_fair_bar = false (2026-11-23: every asset keeps its best
% so far; the user decides whether it trades).
% Writes runs/choose_<ASSET>.csv (every candidate), runs/choose_<ASSET>_strategy.mat (members' contributions on the union of
% inputs, for export_strategies.py), runs/choose_<ASSET>_daily.csv and runs/choose_winners.csv (for report_evo_assets.py).
if nargin < 2 || isempty(which), which = 'groups'; end
root = fileparts(mfilename('fullpath')); addpath(root);
work = fullfile(root, '..', '_work', 'evo'); runs = fullfile(work, 'runs');
[sets, ~, data_dir, tag] = evo_inputs_plan(which);       % data_dir: the input dataset (family sets have their own)
[Dall, names_all] = evo_load(fullfile(work, data_dir), {'knn_'});
order = {Dall.asset};
if nargin < 1 || isempty(assets), assets = order; end
if ischar(assets) || isstring(assets), assets = cellstr(assets); end
Fall = numel(names_all);
groups_file = fullfile(root, '..', '..', '..', 'models', 'evo', 'input_groups.json');
G = struct(); if isfile(groups_file), G = jsondecode(fileread(groups_file)); end
wrows = {};
for a = 1:numel(assets)
    asset = upper(assets{a}); ia = find(strcmp(order, asset), 1);
    if isempty(ia), fprintf('[choose] %s: no dataset\n', asset); continue, end
    cand = struct('name', {}, 'members', {}, 'P', {}, 'X', {});
    Pm_all = []; Xm_all = zeros(Fall + 4, 0); Pm_set = []; Xm_set = zeros(Fall + 4, 0);
    best_v = -inf; best = [];
    chosen = 'base';
    if isfield(G, 'assets') && isfield(G.assets, asset) && isfield(G.assets.(asset), 'set'), chosen = G.assets.(asset).set; end
    cfg0 = [];
    for s = 1:size(sets, 1)
        f = fullfile(runs, sprintf('%s_%s_%s_leaders.mat', tag, sets{s, 1}, asset));
        if ~isfile(f), continue, end
        S = load(f);
        cfg0 = S.cfg;
        [Ds, names_s] = evo_load(fullfile(work, sets{s, 3}), sets{s, 2});
        Ds = evo_prepare(Ds, S.cfg); d = Ds(ia);
        if ~strcmp(d.asset, asset), error('evo_choose: %s is not at place %d of %s', asset, ia, sets{s, 3}); end
        Fs = numel(names_s);
        [~, loc] = ismember(names_s, names_all);
        fam_set = strcmp(sets{s, 3}, 'data_fam');
        if fam_set
            % one weight per input family (evo_families.m): the strategy is turned into the same strategy on the inputs, and its
            % positions are taken from that form on the input dataset, which is what the app will trade
            FM = load(fullfile(work, 'data_fam', [asset '_evo.mat']), 'fam_A', 'fam_c', 'fam_src_names', 'feature_names');
            Dp = evo_prepare(Dall, S.cfg); dfull = Dp(ia);
        end
        for k = unique(S.T.restart)'
            j = find(S.T.restart == k, 1, 'last');
            x = S.X(:, j);
            if fam_set
                xu = evo_family_to_inputs(x, FM, names_s, names_all);
                [~, P] = evo_returns(dfull, xu, S.cfg);
                sc = evo_fair_scores_pos(dfull, P, S.cfg);
            else
                [~, P] = evo_returns(d, x, S.cfg);
                sc = evo_fair_scores_pos(d, P, S.cfg);
                xu = zeros(Fall + 4, 1);
                xu(loc) = x(1:Fs) * sqrt(Fall / Fs);            % same score on the union of inputs (score = Z w / sqrt(F) + b)
                xu(Fall + 1:end) = x(Fs + 1:end);
            end
            if sc(1) > 0 && sc(2) > 0
                Pm_all(:, end + 1) = P; Xm_all(:, end + 1) = xu; %#ok<AGROW>
                if strcmp(sets{s, 1}, chosen), Pm_set(:, end + 1) = P; Xm_set(:, end + 1) = xu; end %#ok<AGROW>
            end
            v = min(sc(1), sc(2));
            if v > best_v, best_v = v; best = struct('P', P, 'X', xu, 'name', sprintf('best (%s restart %d)', sets{s, 1}, k)); end
        end
    end
    if isempty(cfg0), fprintf('[choose] %s: no group-test runs\n', asset); continue, end
    Dp = evo_prepare(Dall, cfg0); d = Dp(ia);
    live = fullfile(root, '..', '..', '..', 'models', 'evo', [asset '.json']);
    if isfile(live)
        J = jsondecode(fileread(live));
        [tf, loc] = ismember(J.feature_names, names_all);
        % a network strategy (2026-12-11, scripts/research/nn/retrain_nn.py) has no weight per input: the Retrain scores it in Python
        % (retrain_nn.py), with the same scorer, and compares it there with these candidates and the networks
        is_net = isfield(J, 'members') && ((isstruct(J.members) && isfield(J.members, 'net')) || ...
            (iscell(J.members) && any(cellfun(@(m) isfield(m, 'net'), J.members))));
        if is_net
            fprintf('[choose] %s: the live strategy is a network; scored in Python (retrain_nn.py)\n', asset);
            tf = false;
        end
        if all(tf)
            % a live file is one strategy (w, bias, ...) or an average of members (2026-11-14; core/evo_strategy.positions trades
            % the average of the members' positions), so score it the same way
            if isfield(J, 'members') && ~isempty(J.members)
                M = J.members; if ~iscell(M), M = num2cell(M); end
            else
                M = {J};
            end
            xl = zeros(Fall + 4, numel(M)); Pl = zeros(numel(d.r), numel(M));
            for k = 1:numel(M)
                m = M{k};
                xl(loc, k) = m.w(:) * sqrt(Fall / numel(J.feature_names));
                xl(Fall + 1:end, k) = [m.bias; m.dead_band; m.gain; m.smoothing];
                [~, Pl(:, k)] = evo_returns(d, xl(:, k), cfg0);
            end
            cand(end + 1) = struct('name', 'live', 'members', numel(M), 'P', mean(Pl, 2), 'X', xl); %#ok<AGROW>
        end
    end
    if ~isempty(best), cand(end + 1) = struct('name', best.name, 'members', 1, 'P', best.P, 'X', best.X); end %#ok<AGROW>
    set_name = ['avg_' chosen]; if strcmp(chosen, 'all'), set_name = 'avg_all_set'; end   % not the same as avg_all (every set)
    if size(Pm_set, 2) >= 2, cand(end + 1) = struct('name', set_name, 'members', size(Pm_set, 2), 'P', mean(Pm_set, 2), 'X', Xm_set); end %#ok<AGROW>
    if size(Pm_all, 2) >= 2, cand(end + 1) = struct('name', 'avg_all', 'members', size(Pm_all, 2), 'P', mean(Pm_all, 2), 'X', Xm_all); end %#ok<AGROW>
    rows = {}; worst = -inf(1, numel(cand)); ok = false(1, numel(cand));
    for c = 1:numel(cand)
        [sc, g, pen, dd] = evo_fair_scores_pos(d, cand(c).P, cfg0);
        worst(c) = min(sc);
        ok(c) = all(sc > 0) && all(pen <= cfg0.dd_tol);              % the fair bar itself (a strategy must pass it to exist)
        p = @(v) 100 * (exp(v) - 1);
        rows(end + 1, :) = {asset, cand(c).name, cand(c).members, ok(c), sc(1), sc(2), sc(3), worst(c), p(g(1)), p(g(2)), p(g(3)), ...
            100 * (exp(-dd(1)) - 1), 100 * (exp(-dd(2)) - 1), 100 * (exp(-dd(3)) - 1), pen(1), pen(2), pen(3)}; %#ok<AGROW>
    end
    T = cell2table(rows, 'VariableNames', {'asset', 'candidate', 'members', 'passes_fair_bar', 'score_train', 'score_validation', ...
        'score_test', 'worst', 'growth_train', 'growth_validation', 'growth_test', 'drawdown_train', 'drawdown_validation', ...
        'drawdown_test', 'deeper_fall_train', 'deeper_fall_validation', 'deeper_fall_test'});
    writetable(T, fullfile(runs, ['choose_' asset '.csv']));
    % Eligible = passes the fair bar. The best eligible worst score wins; a live strategy that passes stays unless an eligible
    % candidate beats it. When nothing passes (2026-11-23, user: "every asset should have their best so far, I will decide if they
    % are on or not"), the asset still gets its best: the candidate with the best worst score, the live one included, flagged as
    % failing the bar (passes_fair_bar = false in the strategy file). A failing strategy never trades unless the user switches it on.
    il = find(strcmp({cand.name}, 'live'), 1);
    live_ok = ~isempty(il) && ok(il);
    elig = find(ok & ~strcmp({cand.name}, 'live'));
    ib = [];
    if ~isempty(elig)
        [~, k] = max(worst(elig)); ib = elig(k);
        if live_ok && worst(il) >= worst(ib), ib = il; end
    elseif live_ok
        ib = il;
    elseif ~isempty(cand)
        [~, ib] = max(worst);                                      % best so far, failing the bar
        if ~isempty(il) && worst(il) >= worst(ib), ib = il; end
    end
    desc = strjoin(arrayfun(@(c) sprintf('%s worst %+.3f%s', cand(c).name, worst(c), pick_flag(ok(c))), 1:numel(cand), 'uni', 0), ' | ');
    if isempty(ib)
        fprintf('[choose] %s: NONE (no candidate) | %s\n', asset, desc);
    elseif ok(ib)
        fprintf('[choose] %s: pick %s (%d member(s)) | %s\n', asset, cand(ib).name, cand(ib).members, desc);
    else
        fprintf('[choose] %s: pick %s (%d member(s)), FAILS THE FAIR BAR (best so far; off until you switch it on) | %s\n', ...
            asset, cand(ib).name, cand(ib).members, desc);
    end
    if isempty(ib) || strcmp(cand(ib).name, 'live')
        f = fullfile(runs, ['choose_' asset '_strategy.mat']); if isfile(f), delete(f); end
        f = fullfile(runs, ['choose_' asset '_daily.csv']); if isfile(f), delete(f); end
        continue                                                   % the app keeps its file (or the asset stays on the KNN)
    end
    pick = cand(ib);
    Gd = evo_returns_pos(d, pick.P, cfg0);
    D2 = table(string(d.dates), d.role, d.r, pick.P, Gd, d.dd, repmat(d.fund, numel(d.r), 1), 'VariableNames', ...
        {'date', 'role', 'asset_return', 'position', 'log_growth', 'calendar_days', 'funding'});
    writetable(D2, fullfile(runs, ['choose_' asset '_daily.csv']));
    X = pick.X; feature_names = names_all; lev = d.lev; emax = cfg0.Emax; candidate = pick.name; passes_fair_bar = ok(ib); %#ok<NASGU>
    save(fullfile(runs, ['choose_' asset '_strategy.mat']), 'X', 'feature_names', 'lev', 'emax', 'candidate', 'passes_fair_bar', '-v7');
    wrows(end + 1, :) = {asset, d.lev * cfg0.Emax, d.yrs(1), d.yrs(2), d.yrs(3), pick.name, pick.members}; %#ok<AGROW>
end
if ~isempty(wrows)
    W = cell2table(wrows, 'VariableNames', {'asset', 'max_leverage', 'yrs_train', 'yrs_validation', 'yrs_test', 'candidate', 'members'});
    writetable(W, fullfile(runs, 'choose_winners.csv'));
end
fprintf('[choose] DONE\n');
end

function s = pick_flag(ok)
if ok, s = ''; else, s = ' (fails the bar)'; end
end
