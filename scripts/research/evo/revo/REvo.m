function [best_x, fmin, info] = REvo(fun, grad_fun, x0, lb, ub, options, varargin)
%REVO  Ramos Evolutionary algorithm - modular hybrid global optimizer.
%
%   [best_x, fmin, info] = REvo(fun, grad_fun, x0, lb, ub, options, arg1, arg2, ...)
%
%   Minimises fun(x) subject to lb <= x <= ub. Every new candidate comes
%   from one of 78 search "modules": mutation, crossover, differential
%   evolution, L-SHADE, particle swarm, CMA/xNES covariance sampling, ADAM
%   and other gradient steps, history regressions, DMD/Koopman
%   extrapolation, RBF surrogates and hybrids of these. The modules form
%   families (L-SHADE, other DE, covariance, gradient, models,
%   recombination, perturbation).
%
%   Member phase. A population of self-adaptive members on islands (8 of
%   at least 14 members; fewer for small populations). Every member carries
%   its own strategy: probabilities over the families, a chain probability,
%   an anchor (the probability that it searches from its island's best
%   instead of from itself) and a step-size factor. Each generation every
%   member makes one trial with a family drawn from its strategy; inside
%   the family the module follows the modules' decaying credit. Strategies
%   learn from the front: a trial earns credit only for moving past its
%   island's best, and a member's strategy moves toward the family it used
%   by how much that trial's gain per evaluation beats the generation's
%   mean. A trial that improves the point it competes with passes its
%   strategy on to that member; stagnating members copy strategies of
%   recent front winners, and members that stop improving are re-seeded
%   around elite members. A member whose trial improved it may chain a
%   second trial. Every T_mig generations each island's best moves to the
%   next island along a ring. Gradients are bought from the gradient
%   family's share of the evaluations; each gradient refresh also yields up
%   to four L-BFGS steps from the best, and a step that beats the
%   population's own progress per evaluation gets its evaluations back.
%   This phase is what solves hard, rugged fits such as 100+ parameter
%   biological ODE models.
%
%   Population phase. A stall (the best and the population's first
%   quartile both move less than stall_tol of the population's spread over
%   stall_window generations) pulls every strategy halfway back to uniform
%   and grows the population. After handoff_stalls stalls the run goes on
%   in the population phase for the rest of the budget: a fresh,
%   L-SHADE-sized population (phase_np * dim, uniform in the box plus the
%   best point), one trial per member and generation from the competing
%   families (L-SHADE, and DE through its eigenbasis module 44), and
%   L-SHADE's linear population reduction over the remaining evaluations.
%   It finishes problems on which the member phase has stopped making
%   progress (multimodal benchmark functions, smooth problems).
%
%   fun       Objective (function handle or name). Called as
%                 f = fun(X, arg1, arg2, ...)
%             where X is [dim x n], one candidate per column, and f holds
%             the n objective values. Evaluate the columns in a parfor loop
%             to run a whole generation in parallel. For a fun that only
%             takes a single [dim x 1] point, set options.vectorized = false.
%   grad_fun  Gradient (function handle or name), [] or 'fd'. Called as
%                 g = grad_fun(x, arg1, arg2, ...)
%             with x [dim x 1]; g is a dim-vector (extra outputs are
%             ignored). [] uses a 2-evaluation SPSA estimate; 'fd' uses
%             central differences (2*dim points sent to fun in one batch).
%   x0        Start point, dim-vector.
%   lb, ub    Bounds: dim-vectors or scalars; [] or +-Inf for unbounded.
%   options   Struct with the fields to change; see REvo_defaults.
%   arg1,...  Extra arguments forwarded unchanged to fun and grad_fun.
%
%   best_x    Best point found, [dim x 1].
%   fmin      fun(best_x).
%   info      Run history and search state. Pass it back as options.info
%             to continue a run where it stopped (a run that had reached
%             the population phase continues in it).
%
%   Example
%       f = @(X) sum((X - 1).^2, 1);          % vectorized over columns
%       g = @(x) 2*(x - 1);
%       [x, fx] = REvo(f, g, zeros(5,1), -5, 5, struct('maxevals', 2e4));
%
%   See also REvo_defaults, REvo_fd_gradient, REvo_plot.

% ======================= 1. SETUP ========================================
if nargin < 3
    error('REvo:notEnoughInputs', 'REvo needs at least fun, grad_fun and x0.');
end
if nargin < 4, lb = []; end
if nargin < 5, ub = []; end
if nargin < 6 || isempty(options), options = struct(); end
if ischar(fun) || isstring(fun), fun = str2func(char(fun)); end

x0 = double(x0(:)'); dim = numel(x0);
opts = merge_options(REvo_defaults(dim), options);
if ~isempty(opts.seed), rng(opts.seed, 'twister'); end
[lb, ub] = check_bounds(lb, ub, dim);
has_box = ~isempty(lb) && ~isempty(ub) && all(isfinite(lb)) && all(isfinite(ub));

ev_cfg = struct('vectorized', logical(opts.vectorized), ...
    'parallel', logical(opts.parallel), 'fail_value', opts.fail_value);
fcols = @(X) eval_batch(fun, X, ev_cfg, varargin{:});

% Gradient source: user function, central differences or SPSA.
if isempty(grad_fun)
    grad_mode = 'spsa';
elseif (ischar(grad_fun) || isstring(grad_fun)) && any(strcmpi(grad_fun, {'fd', 'cfd'}))
    grad_mode = 'fd';
else
    grad_mode = 'user';
    if ischar(grad_fun) || isstring(grad_fun), grad_fun = str2func(char(grad_fun)); end
end
grad_cost = opts.grad_cost;
if isempty(grad_cost), grad_cost = 2*dim + 1; end
use_qn = logical(opts.quasi_newton) && ~strcmp(grad_mode, 'spsa');
qn = struct('x', [], 'g', [], 'S', zeros(dim, 0), 'Y', zeros(dim, 0), 'm', min(dim, 30), 'failed_at', []);
qn_burst = 4;             % quasi-Newton steps per gradient refresh while they pay off

maxevals     = opts.maxevals;
maxiter      = opts.maxiter;
max_time     = opts.max_time;
target_f     = opts.target_f;
disp_freq    = opts.display;
grad_refresh = max(1, opts.grad_refresh);
T_cov        = opts.T_cov;
T_sens       = opts.T_sens;
stall_window = max(1, round(opts.stall_window));
stall_tol    = opts.stall_tol;
age_max      = opts.age_max;
social_age   = max(1, round(opts.social_age));
eta          = opts.strategy_rate;
eta_fail     = opts.strategy_fail_rate;
use_chain    = logical(opts.chain);
eta_anchor   = opts.anchor_rate;
T_mig        = opts.T_mig;
use_baseline = strcmpi(opts.strategy_update, 'baseline');
g_base       = 0;                        % mean gain per evaluation of the generation's first trials
eta_chain    = opts.chain_rate;
p_explore    = opts.p_explore;
max_eval_archive = max(100, round(opts.max_eval_archive));
n_elite      = max(4, round(opts.refset_size));

% ======================= 2. MODULES AND FAMILIES =========================
n_builtin = 80;
custom_modules = opts.custom_modules;
if isa(custom_modules, 'function_handle'), custom_modules = {custom_modules}; end
n_custom = numel(custom_modules);
modules = n_builtin + n_custom;
builtin_ids = unique(round(opts.modules(:)'));
if any(builtin_ids < 3 | builtin_ids > n_builtin)
    error('REvo:badModules', 'options.modules may only hold built-in module IDs 3..%d.', n_builtin);
end
evo_mods_active = [builtin_ids, n_builtin + (1:n_custom)];
% DE modules 21, 22 and 32 win greedy one-to-one successes that cost the
% population its spread (see REvo's population phase); with module 44 on,
% it stands for them.
if ismember(44, evo_mods_active)
    evo_mods_active = evo_mods_active(~ismember(evo_mods_active, [21 22 32]));
end
if isempty(evo_mods_active)
    error('REvo:noModules', 'No modules enabled: set options.modules or options.custom_modules.');
end
module_names = module_catalog();
for c = 1:n_custom
    module_names{n_builtin + c} = sprintf('custom %d: %s', c, func2str(custom_modules{c}));
end
[family_names, family_ids] = module_families(n_builtin, n_custom);
keep_f = cellfun(@(ids) any(ismember(ids, evo_mods_active)), family_ids);
family_names = family_names(keep_f);
family_ids = cellfun(@(ids) ids(ismember(ids, evo_mods_active)), family_ids(keep_f), 'UniformOutput', false);
n_fam = numel(family_ids);
mod_family = zeros(1, modules);
for f = 1:n_fam, mod_family(family_ids{f}) = f; end
% The gradient family works from the best (the gradient is taken there);
% the model family works from a member's own path (member_paths) or from
% the best's.
use_paths = logical(opts.member_paths);
if use_paths
    from_best_fam = ismember(family_names, {'gradient'});
else
    from_best_fam = ismember(family_names, {'model', 'gradient'});
end
from_best = false(1, modules);
from_best([family_ids{from_best_fam}]) = true;
from_best(12) = true;                    % batch-best exploitation ignores its base point
move_fams = find(~from_best_fam);        % families a chained trial may use
fam_model = find(strcmp(family_names, 'model'));
is_model = false(1, modules);
if ~isempty(fam_model), is_model(family_ids{fam_model}) = true; end
parent_mods = [21 22 32 44 51];          % take the member as parent (F, CR from a memory)
% The population phase needs a module that evolves a population (one of these).
phase_ok = opts.handoff_stalls > 0 && any(ismember(parent_mods, evo_mods_active));
fam_grad = find(strcmp(family_names, 'gradient'));
if isempty(fam_grad), fam_grad = 0; end
pmin = min(opts.strategy_pmin, 0.5 / n_fam);

mod_tr = zeros(1, modules);              % decaying trials and gains per module
mod_cr = zeros(1, modules);
mod_trials = zeros(1, modules);          % whole run
mod_credit = zeros(1, modules);
fam_hist_n = zeros(0, n_fam);            % trials per generation and family (cost-weighted)
fam_hist_s = zeros(0, n_fam);            % gains per generation and family
fam_trace = zeros(0, n_fam);             % mean strategy per generation
soft_resets = zeros(0, 1);               % generations of the stalls
stall_ref = 0;
n_reseeds = 0;
chain_n = 0; chain_s = 0;                % chained trials and their successes

% ======================= 3. POPULATION ===================================
N = opts.pop_n;
if isempty(N), N = min(200, max(40, round(10 * sqrt(dim)))); end
N = max(8, round(N));
pop_max = opts.pop_max;
if isempty(pop_max), pop_max = 4 * N; end

prev = opts.info;
best_x = clip_bounds(x0, lb, ub);
resume_phase = false;                    % the previous run had reached the population phase
if ~isempty(prev)
    if ~isstruct(prev) || ~isfield(prev, 'best_x')
        error('REvo:infoFormat', 'options.info must be the info struct of a REvo run (or checkpoint).');
    end
    if numel(prev.best_x) ~= dim
        error('REvo:infoSize', 'options.info belongs to a %d-variable problem; this one has %d.', ...
            numel(prev.best_x), dim);
    end
    if disp_freq > 0
        fprintf('REvo: warm start from options.info (previous fmin %.6e)\n', prev.fmin);
    end
    resume_phase = phase_ok && isfield(prev, 'phase_info') && ~isempty(prev.phase_info);
end
if ~isempty(prev) && isfield(prev, 'X') && isfield(prev, 'S') && size(prev.S, 2) == n_fam
    X = clip_bounds(prev.X, lb, ub); FX = prev.FX(:); N = size(X, 1);
    FX(any(X ~= prev.X, 2)) = inf;       % members moved by new bounds are re-evaluated by their trials
    S = prev.S; CH = prev.CH(:);
    evals = 0;
else
    % (an info without members, e.g. from an older REvo: start from its best point)
    if ~isempty(prev), best_x = clip_bounds(prev.best_x(:)', lb, ub); end
    X = [best_x; sample_points(N - 1, best_x, lb, ub, has_box, 0.1 * max(1, abs(best_x)))];
    FX = fcols(X');
    evals = N;
    S = ones(N, n_fam) / n_fam;          % family probabilities per member
    CH = opts.chain_init * ones(N, 1);   % chain probability per member
end
AN = opts.anchor_init * ones(N, 1);      % probability that a member searches from the best
SF = ones(N, 1);                         % step-size factor per member (inherited from its successes)
K_win = max(5, round(opts.winner_memory));
W_S = zeros(0, n_fam); W_f = zeros(0, 1); W_s = zeros(0, 1);   % recent front winners: strategy, family, step factor
if ~isempty(prev) && isfield(prev, 'AN') && numel(prev.AN) == N, AN = prev.AN(:); end
age = zeros(N, 1);                       % generations since the member improved
rgain = zeros(N, 1);                     % recent gains (moving average): standing as a strategy donor
K_hist = max(3, round(opts.member_history));
HP = num2cell(X, 2); HF = num2cell(FX);  % each member's own path: its last accepted points and values
[fmin, ib] = min(FX); best_x = X(ib, :);
iter = 0; t_start = tic;
% Islands: the members form K_isl groups; each has its own best, the path
% of that best (its successive points, for the model modules) and its own
% donors. Only the best of each island migrates, along a ring.
K_isl = max(1, min(round(opts.islands), floor(N / max(4, opts.island_min))));
isl = mod((0:N-1)', K_isl) + 1;          % island of each member
IHP = cell(K_isl, 1); IHF = cell(K_isl, 1);
for k = 1:K_isl
    [jb_k, f_k] = island_best(k);
    IHP{k} = X(jb_k, :); IHF{k} = f_k;
end
n_migr = 0;

% ======================= 4. SHARED STATE =================================
m_adam = zeros(1,dim); v_adam = zeros(1,dim); grad_signed = zeros(1,dim);
C = eye(dim); sqrt_C = eye(dim); has_cov = false;
coord_sigma = ones(1,dim) * 0.05;
sensitive_dims = 1:min(dim, max(5, ceil(0.2*dim)));
grad_sq_acc = ones(1,dim)*1e-6;
C_neg_dir = [];
lm_dirs = [];
shade_jso = strcmpi(opts.shade_variant, 'jso');
shade_H = 6 - shade_jso;
lshade_MF = (0.5 - 0.2 * shade_jso) * ones(1, shade_H);
lshade_MCR = (0.5 + 0.3 * shade_jso) * ones(1, shade_H);
if shade_jso, lshade_MF(end) = 0.9; lshade_MCR(end) = 0.9; end
shade_slot = 1;
succ_F = []; succ_CR = []; succ_dF = []; shade_trials = 0;
de_MF = lshade_MF; de_MCR = lshade_MCR; de_slot = 1;
de_sF = []; de_sCR = []; de_sdF = []; de_trials = 0;
shade_arch = zeros(0, dim);              % parents replaced by module-51 trials
last_grad = -inf;                        % generation of the last gradient refresh
grad_one = struct('spsa', 2, 'fd', 2*dim, 'user', grad_cost).(grad_mode);   % evaluations per gradient
grad_tokens = 0;                         % evaluations the gradient family's share has earned
G_pop = 0; E_pop = 0;                    % moving averages of the population's gain of the best and its evaluations
batch_best_x = best_x;
stop_reason = '';
trace_fmin = []; trace_evals = []; trace_q25 = []; trace_gap = []; trace_pop = []; trace_anchor = [];
eval_archive_X = X; eval_archive_F = FX;
hist_pos = best_x; hist_fmin = fmin;
hist_best_mod = []; hist_best_mod_iter = [];
hist_imp_mod = []; hist_imp_iter = [];

if disp_freq > 0
    fprintf(['REvo: dim=%d | members=%d (up to %d) in %d islands | families=%d | modules=%d | ' ...
        'gradient=%s | start f=%.6e\n'], dim, N, pop_max, K_isl, n_fam, numel(evo_mods_active), grad_mode, FX(1));
end

% ======================= 5. MAIN LOOP ====================================
while true
    if fmin <= target_f,         stop_reason = 'target_f'; break; end
    if evals >= maxevals,        stop_reason = 'maxevals'; break; end
    if iter >= maxiter,          stop_reason = 'maxiter';  break; end
    if toc(t_start) >= max_time, stop_reason = 'max_time'; break; end
    if resume_phase,             stop_reason = 'handoff';  break; end

    [gap, q25] = pop_gap(FX, fmin);

    % --- Stall: strategies halfway back to uniform, population grows ---
    % After handoff_stalls stalls the population phase takes over.
    if iter > stall_ref + stall_window
        j = iter - stall_window;
        stalled = (trace_fmin(j) - fmin) <= stall_tol * trace_gap(j) && ...
            (trace_q25(j) - q25) <= stall_tol * trace_gap(j);
        if stalled
            stall_ref = iter;
            soft_resets(end+1, 1) = iter + 1; %#ok<AGROW>
            if phase_ok && numel(soft_resets) >= opts.handoff_stalls
                stop_reason = 'handoff'; break;
            end
            S = 0.5 * S + 0.5 / n_fam;
            mod_tr = 0.2 * mod_tr; mod_cr = 0.2 * mod_cr;
            n_add = min(pop_max, ceil(1.5 * N)) - N;
            if n_add > 0
                % half spread over the box, half around elite members at the
                % population's spread; evaluated by their first trial
                Xn = [sample_points(ceil(n_add / 2), best_x, lb, ub, has_box, 10 * max(1, abs(best_x))); ...
                    around_elite(floor(n_add / 2), 0)];
                X = [X; Xn]; FX = [FX; inf(n_add, 1)]; %#ok<AGROW>
                S = [S; repmat(mean(S, 1), n_add, 1)]; %#ok<AGROW>
                CH = [CH; mean(CH) * ones(n_add, 1)]; %#ok<AGROW>
                AN = [AN; mean(AN) * ones(n_add, 1)]; %#ok<AGROW>
                SF = [SF; exp(mean(log(SF))) * ones(n_add, 1)]; %#ok<AGROW>
                age = [age; zeros(n_add, 1)]; rgain = [rgain; zeros(n_add, 1)]; %#ok<AGROW>
                HP = [HP; num2cell(Xn, 2)]; HF = [HF; num2cell(inf(n_add, 1))]; %#ok<AGROW>
                isl = [isl; mod(N + (0:n_add-1)', K_isl) + 1]; %#ok<AGROW>
                N = N + n_add;
            end
            if disp_freq > 0
                fprintf('REvo: generation %d: stalled -> strategies pulled toward uniform, %d members\n', ...
                    iter + 1, N);
            end
        end
    end

    % --- Members that stopped improving ---
    fin = isfinite(FX);
    med = median(FX(fin));
    old = find(age >= age_max & FX > med);
    for k = 1:K_isl, old(old == island_best(k)) = []; end
    if ~isempty(old)
        for i = old', X(i, :) = around_elite(1, isl(i)); end
        FX(old) = inf; age(old) = 0; rgain(old) = 0;
        for i = old'
            d = strategy_donor();
            CH(i) = CH(d); AN(i) = AN(d);
            [S(i, :), SF(i)] = winner_strategy(S(d, :), SF(d));
            HP{i} = X(i, :); HF{i} = inf;
        end
        n_reseeds = n_reseeds + numel(old);
    end
    lazy = find(age > 0 & mod(age, social_age) == 0);
    for i = lazy'
        d = strategy_donor();
        Sw = winner_strategy(S(d, :), SF(d));
        S(i, :) = 0.5 * S(i, :) + 0.5 * Sw;
    end

    % --- Each member draws a family from its strategy, mutated for this
    % trial (a quarter of the trials: every probability times 1 +- 0.4, as
    % in REVO_lite), and a step-size factor (log-normal) ---
    S_tr = S;
    mut = rand(N, 1) < 0.25;
    if any(mut)
        S_tr(mut, :) = S(mut, :) .* (1 + 0.8 * (rand(nnz(mut), n_fam) - 0.5));
        S_tr(mut, :) = max(S_tr(mut, :), pmin);
        S_tr(mut, :) = S_tr(mut, :) ./ sum(S_tr(mut, :), 2);
    end
    SF_tr = min(1e3, max(1e-3, SF .* exp(0.3 * randn(N, 1))));
    fam_of = 1 + sum(rand(N, 1) > cumsum(S_tr, 2), 2);
    fam_of = min(fam_of, n_fam);
    fam_cum = family_module_weights();

    % Scales of this generation's gains: the population's values, the best's
    % typical improvement (median of its last 10) and each island's
    sorted_f = sort(FX(isfinite(FX)));
    d_best = -diff(hist_fmin(max(1, end-10):end));
    d_best = d_best(d_best > 0 & isfinite(d_best));
    if isempty(d_best), ref_best = 0.1 * gap; else, ref_best = median(d_best); end
    fbk0 = zeros(K_isl, 1); ref_k = zeros(K_isl, 1);
    for k = 1:K_isl
        [~, fbk0(k)] = island_best(k);
        d_k = -diff(IHF{k}(max(1, end-10):end));
        d_k = d_k(d_k > 0 & isfinite(d_k));
        if isempty(d_k), ref_k(k) = ref_best; else, ref_k(k) = median(d_k); end
    end

    % --- Gradient at the best, paid from the gradient family's share ---
    % Every generation the family earns its mean share of the population's
    % evaluations; a gradient (and each quasi-Newton step after it) is
    % bought from these savings, so the family spends what its share gives
    % it and no more (the first gradient is free). A quasi-Newton step that
    % improves the best by more per evaluation than the population's own
    % trials do (moving averages G_pop / E_pop) gets its evaluations and its
    % gradient's back, so gradient work that beats the population is not
    % limited by the share.
    n_grad = 0;
    if fam_grad > 0
        n_grad = nnz(fam_of == fam_grad);
        grad_tokens = min(grad_tokens + mean(S(:, fam_grad)) * N, 2 * (qn_burst + 1) * grad_one);
    end
    aux_cost = 0; aux_gain = 0;
    if iter == 0 || (n_grad > 0 && iter - last_grad >= grad_refresh && grad_tokens >= grad_one)
        last_grad = iter;
        [g_new, ev_used] = gradient_at(best_x);
        grad_signed = sanitize_gradient(g_new, dim, opts.grad_clip);
        evals = evals + ev_used;
        aux_cost = aux_cost + ev_used * (iter > 0);
        grad_tokens = grad_tokens - ev_used * (iter > 0);
        g_ev = ev_used * (iter > 0);
        if use_qn
            for b = 1:qn_burst
                [qn, x_q, f_q, ev_q, good] = qn_step(qn, fcols, best_x, fmin, g_new, lb, ub);
                evals = evals + ev_q;
                aux_cost = aux_cost + ev_q;
                grad_tokens = grad_tokens - ev_q;
                if f_q < fmin
                    aux_gain = aux_gain + gain_of(fmin, fmin - f_q, f_q);
                    if (fmin - f_q) / max(1, ev_q + g_ev) > G_pop / max(1, E_pop)
                        grad_tokens = min(grad_tokens + ev_q + g_ev, 2 * (qn_burst + 1) * grad_one);
                    end
                    set_best(ib, x_q, f_q, -3);
                end
                if ~good || b == qn_burst || evals >= maxevals || fmin <= target_f || ...
                        grad_tokens < grad_one, break; end
                [g_new, ev_used] = gradient_at(best_x);
                grad_signed = sanitize_gradient(g_new, dim, opts.grad_clip);
                evals = evals + ev_used;
                aux_cost = aux_cost + ev_used;
                grad_tokens = grad_tokens - ev_used;
                g_ev = ev_used;
            end
        end
    end
    fam_cost = ones(1, n_fam);
    if n_grad > 0, fam_cost(fam_grad) = 1 + aux_cost / n_grad; end

    % --- Sensitivity-aware subspace, coordinate scales ---
    if mod(iter, T_sens) == 0 || iter == 0
        [~, si] = sort(abs(grad_signed), 'descend');
        sensitive_dims = si(1:min(dim, max(5, ceil(0.2*dim))));
    end
    if use_paths, Hb = HP{ib}; else, Hb = hist_pos; end   % the best's path
    if size(Hb,1) > 2
        recent_delta = abs(Hb(end,:) - Hb(end-1,:));
        coord_sigma = 0.9*coord_sigma + 0.1*max(recent_delta, 1e-8);
        coord_sigma = max(coord_sigma, 1e-8);
    end

    params_k = cell(K_isl, 1);
    for k = 1:K_isl, params_k{k} = shared_params(k); end

    % --- One trial per member ---
    G = zeros(N, dim); g_mod = zeros(N, 1); g_tgt = zeros(N, 1);
    g_F = nan(N, 1); g_CR = nan(N, 1);
    g_anc = rand(N, 1) < AN;             % searches from the best this generation
    g_free = false(N, 1);                % the anchor was the member's choice
    for i = 1:N
        m = pick_module(fam_of(i));
        g_free(i) = ~ismember(m, parent_mods) && ~from_best(m);
        [G(i,:), g_F(i), g_CR(i), g_tgt(i)] = make_trial(m, i, params_k{isl(i)}, g_anc(i), SF_tr(i));
        g_mod(i) = m;
    end

    f_pre = fmin; ev_pre = evals;          % for the population's own rate of progress
    vals = fcols(G');
    evals = evals + N;
    iter = iter + 1;
    add_to_archive(G, vals);
    [~, bb] = min(vals); batch_best_x = G(bb, :);
    best_mod = g_mod(bb);

    % --- One-to-one selection and credit ---
    age = age + 1;
    gains = zeros(N, 1); own_succ = false(N, 1);
    fam_try = zeros(1, n_fam); fam_gain = zeros(1, n_fam);
    % Strategies learn from the front (as in REVO_lite): a trial's front gain
    % is how far it moved past its island's best at the start of the
    % generation (in units of that best's typical improvement, at most 1);
    % improving a member only keeps the trial's strategy and step factor
    % with that member.
    gfront = zeros(N, 1);
    for i = 1:N
        j = g_tgt(i); if j < 0, j = nearest_member(G(i,:), -j); end
        gains(i) = select_trial(j, G(i,:), vals(i), g_mod(i), g_F(i), g_CR(i));
        own_succ(i) = gains(i) > 0 && j == i;
        if gains(i) > 0, S(i, :) = S_tr(i, :); SF(i) = SF_tr(i); end
        ti = isl(j);
        if vals(i) < fbk0(ti)
            gfront(i) = min(1, (fbk0(ti) - vals(i)) / ref_k(ti));
            W_S = [W_S(max(1, end-K_win+2):end, :); S_tr(i, :)];
            W_f = [W_f(max(1, end-K_win+2):end); fam_of(i)];
            W_s = [W_s(max(1, end-K_win+2):end); SF_tr(i)];
        end
    end
    if n_grad > 0 && aux_gain > 0      % quasi-Newton gains go to the members that paid for them
        ig = fam_of == fam_grad;
        gfront(ig) = min(1, gfront(ig) + aux_gain / n_grad);
    end
    g_base = sum(gfront) / sum(fam_cost(fam_of));   % mean front gain per evaluation
    for i = 1:N
        f = fam_of(i);
        learn(i, f, gfront(i), fam_cost(f));
        fam_try(f) = fam_try(f) + fam_cost(f); fam_gain(f) = fam_gain(f) + gfront(i);
        if g_free(i)    % anchor: toward the choice made if it paid more than the mean
            AN(i) = min(0.98, max(0.02, AN(i) + eta_anchor * (gfront(i) / fam_cost(f) - g_base) ...
                * (g_anc(i) - AN(i))));
        end
    end
    g_first = mean(gains);

    % --- Chained trials from members that improved ---
    if use_chain && ~isempty(move_fams) && evals < maxevals
        ch = find(own_succ & rand(N, 1) < CH);
        if ~isempty(ch)
            for k = 1:K_isl, params_k{k} = shared_params(k); end
            n_ch = numel(ch);
            G2 = zeros(n_ch, dim); m2 = zeros(n_ch, 1); f2 = zeros(n_ch, 1);
            F2 = nan(n_ch, 1); CR2 = nan(n_ch, 1);
            for q = 1:n_ch
                i = ch(q);
                w = S(i, move_fams);
                f2(q) = move_fams(find(rand * sum(w) <= cumsum(w), 1));
                m2(q) = pick_module(f2(q));
                [G2(q,:), F2(q), CR2(q)] = make_trial(m2(q), i, params_k{isl(i)}, false, SF(i));
            end
            v2 = fcols(G2');
            evals = evals + n_ch;
            add_to_archive(G2, v2);
            for q = 1:n_ch
                i = ch(q);
                [~, f_before] = island_best(isl(i));
                g2 = select_trial(i, G2(q,:), v2(q), m2(q), F2(q), CR2(q));
                g2f = 0;
                if v2(q) < f_before, g2f = min(1, (f_before - v2(q)) / ref_k(isl(i))); end
                learn(i, f2(q), g2f, 1);
                fam_try(f2(q)) = fam_try(f2(q)) + 1; fam_gain(f2(q)) = fam_gain(f2(q)) + g2f;
                CH(i) = min(0.9, max(0.02, CH(i) + eta_chain * (g2 - g_first)));
                chain_n = chain_n + 1; chain_s = chain_s + (g2 > 0);
            end
        end
    end
    % the population's own progress of the best per evaluation (moving averages)
    G_pop = 0.8 * G_pop + 0.2 * max(0, f_pre - fmin);
    E_pop = 0.8 * E_pop + 0.2 * (evals - ev_pre);

    % --- L-SHADE and DE memories, archive of replaced parents ---
    arc_max = round((2.6 - 1.6 * shade_jso) * N);
    if size(shade_arch, 1) > arc_max
        shade_arch = shade_arch(randperm(size(shade_arch, 1), arc_max), :);
    end
    if shade_trials >= N
        [lshade_MF, lshade_MCR, shade_slot] = memory_update(lshade_MF, lshade_MCR, shade_slot, ...
            succ_F, succ_CR, succ_dF, shade_jso);
        succ_F = []; succ_CR = []; succ_dF = []; shade_trials = 0;
    end
    if de_trials >= N
        [de_MF, de_MCR, de_slot] = memory_update(de_MF, de_MCR, de_slot, de_sF, de_sCR, de_sdF, shade_jso);
        de_sF = []; de_sCR = []; de_sdF = []; de_trials = 0;
    end

    % --- Migration along the ring of islands ---
    % Every T_mig generations each island's best replaces the worst member
    % of the next island if it is better (with its strategy and step
    % factor); an island whose best it becomes starts a new path there.
    if K_isl > 1 && T_mig > 0 && mod(iter, T_mig) == 0
        src = zeros(K_isl, 1);
        for k = 1:K_isl, src(k) = island_best(k); end
        for k = 1:K_isl
            mt = find(isl == mod(k, K_isl) + 1);
            [~, w] = max(FX(mt)); w = mt(w);
            if FX(src(k)) < FX(w)
                X(w,:) = X(src(k),:); FX(w) = FX(src(k));
                S(w,:) = S(src(k),:); SF(w) = SF(src(k)); AN(w) = AN(src(k)); CH(w) = CH(src(k));
                age(w) = 0; HP{w} = HP{src(k)}; HF{w} = HF{src(k)};
                kt = isl(w);
                if FX(w) < IHF{kt}(end), IHP{kt} = X(w,:); IHF{kt} = FX(w); end
                n_migr = n_migr + 1;
            end
        end
    end

    mod_tr = 0.98 * mod_tr; mod_cr = 0.98 * mod_cr;
    fam_hist_n(iter, :) = fam_try; fam_hist_s(iter, :) = fam_gain;
    fam_trace(iter, :) = mean(S, 1);
    trace_anchor(iter, 1) = mean(AN);
    hist_best_mod(end+1,1) = best_mod; %#ok<AGROW>
    hist_best_mod_iter(end+1,1) = iter; %#ok<AGROW>

    % --- Memetic polish of the best ---
    if opts.local_every > 0 && mod(iter, opts.local_every) == 0
        [x_loc, f_loc, ev_loc] = memetic_polish(fcols, best_x, fmin, grad_signed, lb, ub, ...
            opts.local_steps, opts.local_probe_scale);
        evals = evals + ev_loc;
        if f_loc < fmin, set_best(ib, x_loc, f_loc, 0); end
    end

    grad_sq_acc = 0.95 * grad_sq_acc + 0.05 * (grad_signed.^2);
    if use_paths, Hb = HP{ib}; else, Hb = hist_pos; end
    lm_dirs = build_lm_dirs(Hb, min(10, max(3, round(sqrt(dim)))));

    % --- Covariance of the best members (Ledoit-Wolf shrinkage) ---
    if T_cov > 0 && mod(iter, T_cov) == 0 && iter > T_cov*2
        try
            fin = find(isfinite(FX));
            [~, srt] = sort(FX(fin)); srt = fin(srt);
            mu_cov = min(20, floor(numel(srt)/2));
            wc = log(mu_cov+1) - log(1:mu_cov); wc = wc/sum(wc);
            sel = X(srt(1:mu_cov),:);
            dfs = sel - wc*sel;
            C_new = dfs'*diag(wc)*dfs;
            trace_c = max(1e-10, trace(C_new));
            alpha_lw = min(1.0, max(0.01, 1 - (mu_cov/dim)^2));
            C_new = (1-alpha_lw)*C_new + alpha_lw*(trace_c/dim)*eye(dim);
            C = 0.85*C + 0.15*C_new;
            C = (C+C')/2;
            [VC, DC] = eig(C); dc = max(diag(DC), 1e-10);
            C = VC*diag(dc)*VC';
            sqrt_C = VC*diag(sqrt(dc));
            has_cov = true;
            worst_n = min(10, floor(numel(srt)*0.2));
            if worst_n > 2
                sel_w = X(srt(end-worst_n+1:end),:);
                dfs_w = sel_w - mean(sel_w, 1);
                C_neg = (dfs_w'*dfs_w) / worst_n;
                [V_neg, D_neg] = eig((C_neg + C_neg')/2);
                [~, i_top] = max(diag(D_neg));
                C_neg_dir = V_neg(:, i_top)';
            end
        catch
            % keep the previous covariance
        end
    end

    [gap, q25] = pop_gap(FX, fmin);
    trace_fmin(end+1,1) = fmin; %#ok<AGROW>
    trace_q25(end+1,1) = q25; %#ok<AGROW>
    trace_gap(end+1,1) = gap; %#ok<AGROW>
    trace_evals(end+1,1) = evals; %#ok<AGROW>
    trace_pop(end+1,1) = N; %#ok<AGROW>

    if ~isempty(opts.checkpoint_file) && mod(iter, max(1, opts.checkpoint_every)) == 0
        info = collect_info();
        save(opts.checkpoint_file, 'info');
    end

    if disp_freq > 0 && (mod(iter, disp_freq) == 0 || iter < 3)
        [~, top_f] = max(mean(S, 1));
        fprintf(['T:%6.1f|It:%5d|Pop:%4d|Isl:%d|Fam:%-13s|Ev:%8d|Fmin:%.6e|Q25:%.3e|Succ:%4.1f%%|' ...
            'Chain:%4.2f|Anchor:%4.2f|Mod:%2d|Reseed:%d|Migr:%d\n'], toc(t_start), iter, N, K_isl, ...
            family_names{top_f}, evals, fmin, q25, 100 * mean(gains > 0), mean(CH), mean(AN), best_mod, ...
            n_reseeds, n_migr);
    end
end

% ======================= 6. OUTPUT =======================================
if strcmp(stop_reason, 'handoff')        % no budget left for the population phase?
    if evals >= maxevals
        stop_reason = 'maxevals';
    elseif iter >= maxiter
        stop_reason = 'maxiter';
    elseif toc(t_start) >= max_time
        stop_reason = 'max_time';
    end
end
info = collect_info();

% After handoff_stalls stalls: the population phase from the best point for
% the remaining budget (the rng stream goes on). Its checkpoints hold the
% whole run's info, so a run resumed from one continues in the phase.
if strcmp(stop_reason, 'handoff')
    o5 = phase_options(opts);
    o5.maxevals = maxevals - evals; o5.maxiter = maxiter - iter; o5.offset = [iter evals];
    o5.max_time = max_time - toc(t_start);
    if resume_phase, o5.info = prev.phase_info; end
    if disp_freq > 0
        if resume_phase
            fprintf('REvo: continuing in the population phase for %d evaluations\n', o5.maxevals);
        else
            fprintf('REvo: generation %d: %d stalls -> population phase for the remaining %d evaluations\n', ...
                iter, numel(soft_resets), o5.maxevals);
        end
    end
    info_member = info;
    [~, ~, i5] = population_phase(fun, grad_fun, best_x, lb, ub, o5, ...
        @(i5) merge_phase(info_member, i5), varargin{:});
    info = merge_phase(info_member, i5);
end
if ~isempty(opts.checkpoint_file), save(opts.checkpoint_file, 'info'); end
if disp_freq > 0
    fprintf('REvo: stopped (%s) after %d generations, %d evaluations, %.1f s. fmin = %.10e\n', ...
        info.stop_reason, info.iter, info.evals, info.time, info.fmin);
end
best_x = info.best_x(:); fmin = info.fmin;

    function g = select_trial(j, y, v, m, Fi, CRi)
        % One-to-one selection of trial y (value v, module m) against member
        % j; returns the gain (0 if it did not improve j). Records the
        % successes of the L-SHADE and DE memories and the module's credit.
        g = 0;
        fp = FX(j);
        is_shade = m == 51;
        is_de = ~is_shade && ismember(m, parent_mods) && isfinite(CRi);
        shade_trials = shade_trials + is_shade;
        de_trials = de_trials + is_de;
        if v <= fp
            if v < fp && isfinite(fp)
                dF = fp - v;
                g = gain_of(fp, dF, v);
                if is_shade
                    succ_F(end+1,1) = Fi; succ_CR(end+1,1) = CRi; succ_dF(end+1,1) = dF;
                    shade_arch(end+1,:) = X(j,:);
                elseif is_de
                    de_sF(end+1,1) = Fi; de_sCR(end+1,1) = CRi; de_sdF(end+1,1) = dF;
                end
            end
            if v < fp, age(j) = 0; end
            if v < fmin
                set_best(j, y, v, m);
            else
                remember(j, y, v);
                X(j,:) = y; FX(j) = v;
                island_track(j);
            end
        end
        mod_tr(m) = mod_tr(m) + 1; mod_cr(m) = mod_cr(m) + g;
        mod_trials(m) = mod_trials(m) + 1; mod_credit(m) = mod_credit(m) + g;
    end

    function g = gain_of(fp, dF, v)
        % Gain of improving a point of value fp by dF to v: the share of its
        % distance to the best that it closes, with the best's typical
        % improvement added to that distance (so the best itself gains 1
        % for a typical step of its own), at most 1, times the share of the
        % population the new value beats. Fixing a poor member earns little
        % until it becomes competitive; moving the front earns most.
        g = min(1, dF / (max(0, fp - fmin) + ref_best)) * (1 - sum(sorted_f < v) / max(1, numel(sorted_f)));
    end

    function learn(i, f, g, cost)
        % Move member i's strategy toward family f if its gain per evaluation
        % beats the generation's mean gain per evaluation, away from it if
        % not, in proportion to the difference (a policy-gradient step with
        % the mean as baseline: rare large gains and frequent small ones are
        % weighed by what they yield per evaluation, not by how often they
        % succeed). 'lrp': the earlier rule (toward f by the gain, a fixed
        % share away after a failure).
        if use_baseline
            a = eta * (g / cost - g_base);
            if a > 0
                a = min(1, a);
                S(i,:) = (1 - a) * S(i,:);
                S(i,f) = S(i,f) + a;
            elseif a < 0 && n_fam > 1
                take = min(0.5, -a) * S(i,f);
                S(i,f) = S(i,f) - take;
                o = [1:f-1, f+1:n_fam];
                S(i,o) = S(i,o) + take * S(i,o) / sum(S(i,o));
            end
        elseif g > 0
            a = min(1, eta * g / cost);
            S(i,:) = (1 - a) * S(i,:);
            S(i,f) = S(i,f) + a;
        elseif n_fam > 1
            take = min(0.5, eta_fail * cost) * S(i,f);
            S(i,f) = S(i,f) - take;
            o = [1:f-1, f+1:n_fam];
            S(i,o) = S(i,o) + take * S(i,o) / sum(S(i,o));
        end
        S(i,:) = max(S(i,:), pmin);
        S(i,:) = S(i,:) / sum(S(i,:));
        rgain(i) = 0.9 * rgain(i) + 0.1 * g;
    end

    function [Sw, sw] = winner_strategy(S_d, s_d)
        % A strategy from the recent front winners (REVO_lite's two ways,
        % half the time each): the families' frequencies among the winners,
        % or one winner's strategy; mutated by 1 +- 0.4. Without winners yet,
        % the donor's (S_d, s_d).
        if isempty(W_f)
            Sw = S_d; sw = s_d;
        else
            kw = randi(numel(W_f));
            if rand < 0.5
                Sw = (accumarray(W_f, 1, [n_fam 1])' + 1) / (numel(W_f) + n_fam);
            else
                Sw = W_S(kw, :);
            end
            sw = W_s(kw);
        end
        Sw = max(Sw .* (1 + 0.8 * (rand(1, n_fam) - 0.5)), pmin);
        Sw = Sw / sum(Sw);
    end

    function d = strategy_donor()
        % A member chosen in proportion to its recent gains (uniform if none gained).
        wd = rgain;
        if sum(wd) <= 0, d = randi(N); return; end
        d = find(rand * sum(wd) <= cumsum(wd), 1);
        if isempty(d), d = N; end
    end

    function j = nearest_member(y, kq)
        % The evaluated member of island kq nearest to y (crowding: a trial
        % made from the island's best replaces it or a member next to it, so
        % many trials can succeed there without copying its basin over the
        % island).
        fin_n = find(isfinite(FX) & isl == kq);
        if isempty(fin_n), j = island_best(kq); return; end
        [~, kn] = min(sum((X(fin_n,:) - y).^2, 2));
        j = fin_n(kn);
    end

    function [jb, fb] = island_best(kq)
        % Best member of island kq and its value.
        mq = find(isl == kq);
        [fb, qb] = min(FX(mq));
        jb = mq(qb);
    end

    function island_track(j)
        % If member j is now better than its island's best so far, extend
        % the island's path of bests with it.
        kq = isl(j);
        if FX(j) < IHF{kq}(end)
            IHP{kq} = [IHP{kq}(max(1, end-198):end, :); X(j,:)];
            IHF{kq} = [IHF{kq}(max(1, end-198):end); FX(j)];
        end
    end

    function remember(j, x, f)
        % Add x (value f) to member j's own path before it moves there: a
        % member without a value starts a new path, a tie moves the last point.
        if ~isfinite(FX(j))
            HP{j} = x; HF{j} = f;
        elseif f < FX(j)
            HP{j} = [HP{j}(max(1, end-K_hist+2):end, :); x];
            HF{j} = [HF{j}(max(1, end-K_hist+2):end); f];
        else
            HP{j}(end,:) = x;
        end
    end

    function prm = member_view(prm, i)
        % The modules' history fields from member i's own path: its points
        % and values, step sizes and speeds (a member's own step-size
        % adaptation). A path shorter than 3 points keeps the best's.
        Hp = HP{i};
        if size(Hp, 1) < 3, return; end
        prm.hist_pos = Hp; prm.hist_fmin = HF{i}; prm.hist_last = Hp(end,:);
        d_hist = diff(Hp, 1, 1);
        step_norms = vecnorm(d_hist, 2, 2);
        nz_steps = step_norms(step_norms > 0);
        if isempty(nz_steps), step_scale = 1; else, step_scale = median(nz_steps); end
        prm.speed = min(step_norms' ./ max(step_scale, 1e-12), 10);
        step_abs = min(max(abs(d_hist), prm.pulsemin), prm.pulsemax * 2);
        prm.ppr_mean = min(max(mean(step_abs, 1), max(prm.pulsemin, 1e-8)), prm.pulsemax * 2);
        prm.ppr_std  = min(max(std(step_abs, 0, 1), 0.1 * prm.ppr_mean), prm.pulsemax * 2);
    end

    function set_best(j, x, f, m)
        % Member j becomes (or stays) the best with point x and value f.
        remember(j, x, f);
        X(j,:) = x; FX(j) = f;
        ib = j; best_x = x; fmin = f;
        hist_pos = [hist_pos; best_x]; hist_fmin = [hist_fmin; fmin];
        hist_imp_mod(end+1,1) = m;
        hist_imp_iter(end+1,1) = iter;
        age(j) = 0;
        island_track(j);
    end

    function Xn = around_elite(n, kq)
        % n points around random members of the best fifth of island kq (0:
        % of the population), at its spread per coordinate.
        if n <= 0, Xn = zeros(0, dim); return; end
        fin_e = find(isfinite(FX) & (kq == 0 | isl == kq));
        if numel(fin_e) < 2, fin_e = find(isfinite(FX)); end
        [~, o] = sort(FX(fin_e)); o = fin_e(o);
        top = o(1:max(1, ceil(0.2 * numel(o))));
        sig = std(X(fin_e,:), 0, 1);
        if has_box
            sig = max(sig, 1e-3 * (ub - lb));
        else
            sig = max(sig, 1e-3 * max(1, abs(best_x)));
        end
        Xn = clip_bounds(X(top(randi(numel(top), n, 1)), :) + randn(n, dim) .* sig, lb, ub);
    end

    function fc = family_module_weights()
        % Cumulative module weights per family: decayed credit rate, shrunk
        % toward the family's pooled rate, squared.
        fc = cell(1, n_fam);
        for ff = 1:n_fam
            ids = family_ids{ff};
            tr = mod_tr(ids); cr = mod_cr(ids);
            wm = ((cr + 2 * sum(cr) / max(1, sum(tr))) ./ (tr + 2) + 1e-12).^2;
            fc{ff} = cumsum(wm) / sum(wm);
        end
    end

    function m = pick_module(f)
        ids = family_ids{f};
        if rand < p_explore
            m = ids(randi(numel(ids)));
        else
            kp = find(rand <= fam_cum{f}, 1);
            if isempty(kp), kp = numel(ids); end
            m = ids(kp);
        end
    end

    function [y, Fi, CRi, tgt] = make_trial(m, i, prm, anc, sf)
        % Trial of module m for member i (prm: its island's state), from its
        % island's best if anc (or if the module always works from a best),
        % with the modules' step sizes times sf; tgt is the member it
        % competes with (-k: the member of island k nearest to the trial).
        % The gradient modules work from the overall best, where the
        % gradient is taken.
        Fi = NaN; CRi = NaN;
        prm.ppr_mean = sf * prm.ppr_mean; prm.ppr_std = sf * prm.ppr_std;
        prm.coord_sigma = sf * prm.coord_sigma;
        ki = isl(i);
        xb = X(island_best(ki), :);
        if ismember(m, parent_mods)
            mki = find(isl == ki);
            prm.parent_slot = find(mki == i);
            prm.refset_vals_k = FX(mki);
            [y, Fi, CRi] = execute_module(m, xb, X(mki,:), grad_signed, dim, prm);
            base = X(i,:); tgt = i;
        elseif fam_grad > 0 && mod_family(m) == fam_grad
            [y, Fi, CRi] = execute_module(m, best_x, prm.elite, grad_signed, dim, prm);
            base = best_x; tgt = -isl(ib);
        elseif anc || from_best(m) || (use_paths && is_model(m) && size(HP{i}, 1) < 3)
            % (a model module needs a path: a member without one borrows its island best's)
            [y, Fi, CRi] = execute_module(m, xb, prm.elite, grad_signed, dim, prm);
            base = xb; tgt = -ki;
        else
            if use_paths, prm = member_view(prm, i); end
            [y, Fi, CRi] = execute_module(m, X(i,:), prm.elite, grad_signed, dim, prm);
            base = X(i,:); tgt = i;
        end
        if any(~isfinite(y)), y = base + 1e-4 * randn(1, dim); end
        y = clip_bounds(y, lb, ub);
    end

    function add_to_archive(Gb, vb)
        eval_archive_X = [eval_archive_X; Gb]; eval_archive_F = [eval_archive_F; vb];
        if size(eval_archive_X,1) > max_eval_archive
            n_el = round(0.15 * max_eval_archive);
            [~, srt_a] = sort(eval_archive_F);
            keep_e = srt_a(1:n_el);
            idx_rest = srt_a(n_el+1:end);
            [~, sn] = sort(sum(eval_archive_X(idx_rest,:).^2, 2));
            keep_r = idx_rest(sn(round(linspace(1, numel(sn), max_eval_archive - n_el))));
            keep_all = [keep_e; keep_r];
            eval_archive_X = eval_archive_X(keep_all,:);
            eval_archive_F = eval_archive_F(keep_all);
        end
    end

    function params = shared_params(kq)
        % State the modules read for island kq: the path of its best, search
        % geometry, its best members, its members and the memories.
        params = struct();
        params.pulsemax = 0.3; params.pulsemin = 0;
        if use_paths, Hp = HP{ib}; Hf = HF{ib}; else, Hp = IHP{kq}; Hf = IHF{kq}; end
        if size(Hp,1) > 2
            d_hist = diff(Hp, 1, 1);
            step_abs = abs(d_hist);
            step_norms = vecnorm(d_hist, 2, 2);
            nz_steps = step_norms(step_norms > 0);
            if isempty(nz_steps), step_scale = 1;
            else, step_scale = median(nz_steps); end
            params.speed = min(step_norms' ./ max(step_scale, 1e-12), 10);
            step_abs(~isfinite(step_abs)) = params.pulsemin;
            step_abs = min(max(step_abs, params.pulsemin), params.pulsemax * 2);
            ppr_floor = max(params.pulsemin, 1e-8);
            ppr_cap = params.pulsemax * 2;
            params.ppr_mean = min(max(mean(step_abs, 1), ppr_floor), ppr_cap);
            params.ppr_std  = min(max(std(step_abs, 0, 1), 0.1 * params.ppr_mean), ppr_cap);
        else
            params.ppr_mean = ones(1,dim)*(params.pulsemax/2);
            params.ppr_std  = 0.5*params.ppr_mean;
            params.speed = zeros(1,dim);
        end
        params.mean_pmf = 1/dim;
        params.gradjc = abs(grad_signed)/(sum(abs(grad_signed))+1e-12);
        num_hist = size(Hp,1);
        if num_hist > 4 && ~use_paths
            % the best's whole history, subsampled: recent points, a spread of
            % older ones and its best point
            hist_budget = min(num_hist, max(24, min(200, 4 * dim)));
            recent_keep = min(num_hist, max(8, ceil(0.4 * hist_budget)));
            old_keep = max(0, hist_budget - recent_keep);
            idx_recent = (num_hist - recent_keep + 1):num_hist;
            if old_keep > 0 && (num_hist - recent_keep) >= 1
                idx_old = round(linspace(1, num_hist - recent_keep, old_keep));
            else
                idx_old = [];
            end
            hist_fmin_safe = Hf(1:num_hist);
            hist_fmin_safe(~isfinite(hist_fmin_safe)) = inf;
            [~, idx_best_hist] = min(hist_fmin_safe);
            idx_h = unique([idx_old(:); idx_recent(:); idx_best_hist; num_hist]);
            if numel(idx_h) > hist_budget
                idx_h = idx_h(round(linspace(1, numel(idx_h), hist_budget)));
            end
            params.hist_pos = Hp(idx_h,:); params.hist_fmin = Hf(idx_h);
        else
            params.hist_pos = Hp; params.hist_fmin = Hf;
        end
        params.hist_last = Hp(end,:);
        params.besttemp = batch_best_x;
        params.C = C; params.sqrt_C = sqrt_C; params.has_cov = has_cov;
        params.sensitive_dims = sensitive_dims;
        params.coord_sigma = coord_sigma;
        params.lb = lb; params.ub = ub; params.has_box = has_box;
        params.grad_sq_acc = grad_sq_acc;
        params.C_neg_dir = C_neg_dir;
        nat_dir = grad_signed;
        if has_cov, nat_dir = ((C + 1e-6 * eye(dim)) \ grad_signed')'; end
        if norm(nat_dir) > 0, nat_dir = nat_dir / norm(nat_dir); end
        params.nat_dir = nat_dir;
        params.m_adam = m_adam; params.v_adam = v_adam;
        params.mutation_floor = opts.mutation_floor;
        params.continuity_alpha = opts.continuity_alpha;
        params.softcap_obj = opts.softcap_obj;
        params.penalty_threshold = opts.penalty_threshold;
        params.sres_pf = opts.sres_pf;
        params.surrogate_lcb_kappa = opts.surrogate_lcb_kappa;
        params.iter = iter;
        params.maxiter = maxiter;
        params.stag_counter = 0;
        params.lm_dirs = lm_dirs;
        params.custom_modules = custom_modules;
        if size(eval_archive_X,1) > 400
            idx_a = round(linspace(1, size(eval_archive_X,1), 400));
            params.archive_X = eval_archive_X(idx_a,:);
            params.archive_F = eval_archive_F(idx_a);
        else
            params.archive_X = eval_archive_X;
            params.archive_F = eval_archive_F;
        end
        % the island, its best members and the memories
        fin_p = find(isfinite(FX) & isl == kq);
        [~, o] = sort(FX(fin_p)); o = fin_p(o);
        if isempty(o), o = find(isl == kq); end
        e = o(1:min(numel(o), n_elite));
        params.elite = X(e,:);
        params.refset_vals_k = FX(e);
        params.pool_X = X(o,:);
        params.pool_best = X(o(1:min(numel(o), max(2, round(0.11 * numel(o))))), :);
        params.shade_jso = shade_jso;
        params.shade_frac = min(1, evals / maxevals);
        params.lshade_MF_k = lshade_MF; params.lshade_MCR_k = lshade_MCR;
        params.shade_arch_k = shade_arch;
        params.de_MF = de_MF; params.de_MCR = de_MCR;
        half = X(o(1:ceil(numel(o) / 2)), :);
        if size(half, 1) < 2
            params.eig_B = eye(dim);
        else
            [params.eig_B, ~] = eig(cov(half));
        end
    end

    function [g, ev] = gradient_at(x)
        switch grad_mode
            case 'spsa'
                [g, ev] = spsa_gradient(fcols, x, lb, ub);
            case 'fd'
                g = fd_gradient_bounded(fcols, x, opts.fd_step, lb, ub);
                ev = 2*dim;
            otherwise
                g = grad_fun(x', varargin{:});
                ev = grad_cost;
        end
    end

    function out = collect_info()
        out = struct();
        out.best_x = best_x(:);
        out.fmin = fmin;
        out.evals = evals;
        out.iter = iter;
        out.time = toc(t_start);
        out.stop_reason = stop_reason;
        out.trace_fmin = trace_fmin;
        out.trace_evals = trace_evals;
        out.trace_q25 = trace_q25;
        out.trace_pop = trace_pop;
        out.hist_fmin = hist_fmin;
        out.hist_pos = hist_pos;
        out.hist_best_mod = hist_best_mod;
        out.hist_best_mod_iter = hist_best_mod_iter;
        out.hist_imp_mod = hist_imp_mod;
        out.hist_imp_iter = hist_imp_iter;
        out.X = X; out.FX = FX; out.S = S; out.CH = CH; out.AN = AN; out.SF = SF;
        out.winner_families = W_f;
        out.islands = isl; out.migrations = n_migr;
        out.island_paths = cellfun(@(h) size(h, 1), IHP);
        out.trace_anchor = trace_anchor;        % mean anchor probability per generation
        out.C = C;
        out.coord_sigma = coord_sigma;
        out.pop_phase_start = NaN;
        out.soft_resets = soft_resets;          % generations of the stalls
        out.reseeds = n_reseeds;
        out.chain_trials = chain_n;
        out.chain_successes = chain_s;
        out.family_credit = fam_hist_s;         % gains per generation and family
        out.family_trials = fam_hist_n;         % trials per generation and family (cost-weighted)
        out.module_trials = mod_trials;
        out.module_credit = mod_credit;
        out.module_names = module_names;
        out.family_names = family_names;
        out.family_share = fam_trace;           % mean strategy per generation
        out.options = rmfield(opts, 'info');
    end
end

function [gp, q] = pop_gap(FX, fmin)
% The population's spread: first quartile of the finite values minus the best.
v = sort(FX(isfinite(FX)));
if isempty(v), q = fmin; else, q = v(max(1, ceil(0.25 * numel(v)))); end
gp = max(q - fmin, 1e-12 * max(1, abs(fmin)));
end

% =========================================================================
% POPULATION PHASE
% =========================================================================
function [best_x, fmin, info] = population_phase(fun, grad_fun, x0, lb, ub, opts, wrap_info, varargin)
%POPULATION_PHASE  The rest of a run after repeated stalls of the member phase.
%
%   REvo's island engine (as REvo 5k), started in its population phase from
%   x0, the member phase's best point; opts come from phase_options. At the
%   first generation the archives become one fresh population (phase_np *
%   dim in total, uniform in the box, with x0 kept once; smaller for small
%   budgets, see phase_ramp), split over the islands. Every member gets one
%   trial per generation from a module of the competing families: L-SHADE
%   (51) and DE through its eigenbasis-crossover module 44 take it as their
%   parent and replace it if not worse; the other modules work from the
%   best and succeed only by improving it. The families' shares follow
%   their squared, windowed success rates (credit: improvement in units of
%   the population's spread); inside a family the modules follow their
%   credit since the phase began. The archives shrink linearly to one
%   member each as the budget runs out (L-SHADE's population size
%   reduction). Gradient refreshes (with their quasi-Newton steps) and
%   polishes of the best are limited to about 10% of the evaluations.
%   wrap_info turns this function's info into the whole run's for the
%   checkpoint file.

x0 = double(x0(:)'); dim = numel(x0);
[lb, ub] = check_bounds(lb, ub, dim);
has_box = ~isempty(lb) && ~isempty(ub) && all(isfinite(lb)) && all(isfinite(ub));

ev_cfg = struct('vectorized', logical(opts.vectorized), ...
    'parallel', logical(opts.parallel), 'fail_value', opts.fail_value);
fcols = @(X) eval_batch(fun, X, ev_cfg, varargin{:});

% Gradient source: user function, central differences or SPSA.
if isempty(grad_fun)
    grad_mode = 'spsa';
elseif (ischar(grad_fun) || isstring(grad_fun)) && any(strcmpi(grad_fun, {'fd', 'cfd'}))
    grad_mode = 'fd';
else
    grad_mode = 'user';
    if ischar(grad_fun) || isstring(grad_fun), grad_fun = str2func(char(grad_fun)); end
end
grad_cost = opts.grad_cost;
if isempty(grad_cost), grad_cost = 2*dim + 1; end
grad_evals = struct('spsa', 2, 'fd', 2*dim, 'user', grad_cost);   % evaluations per gradient
% Quasi-Newton steps need a consistent gradient: on for 'fd' and user gradients
use_qn = logical(opts.quasi_newton) && ~strcmp(grad_mode, 'spsa');
qn = struct('x', [], 'g', [], 'S', zeros(dim, 0), 'Y', zeros(dim, 0), 'm', min(dim, 30), 'failed_at', []);
qn_burst = 4;             % quasi-Newton steps per gradient refresh while they pay off

maxevals       = opts.maxevals;
maxiter        = opts.maxiter;
max_time       = opts.max_time;
target_f       = opts.target_f;
disp_freq      = opts.display;
it0 = opts.offset(1); ev0 = opts.offset(2);   % the member phase's generations and evaluations (display)
grad_refresh   = max(1, opts.grad_refresh);
c_ucb          = opts.c_ucb;
K_islands      = max(1, round(opts.K_islands));
T_mig          = opts.T_mig;
T_cov          = opts.T_cov;
T_sens         = opts.T_sens;
T_stag_max     = opts.T_stag;
use_surrogate  = opts.use_surrogate;
surr_warmup    = opts.surrogate_warmup;
smooth_modules = opts.smooth_modules;
module_inertia = opts.module_inertia;
continuity_alpha = opts.continuity_alpha;
adaptive_continuity = opts.adaptive_continuity;
continuity_off_stag = opts.continuity_off_stag;
cont_step_floor = opts.cont_step_floor;
hard_stag_explore = opts.hard_stag_explore;
softcap_obj    = opts.softcap_obj;
penalty_threshold = opts.penalty_threshold;
sres_pf        = opts.sres_pf;
local_every    = opts.local_every;
local_steps    = opts.local_steps;
local_probe_scale = opts.local_probe_scale;
surrogate_lcb_kappa = opts.surrogate_lcb_kappa;
grad_tol       = opts.grad_tol;
improve_tol    = opts.improve_tol;
sa_cooling     = opts.sa_cooling;
sa_delta_frac  = opts.sa_delta_frac;
T_stag_micro   = opts.T_stag_micro;
max_eval_archive = max(100, round(opts.max_eval_archive));
stall_window   = max(1, round(opts.stall_window));
stall_tol      = opts.stall_tol;
if isempty(cont_step_floor)
    if has_box
        cont_step_floor = max(1e-3, 5e-4 * median(abs(ub - lb)));
    else
        cont_step_floor = 5e-3;
    end
end

% ======================= 2. POPULATION ===================================
pop_maxn = max(50, opts.pop_size);
pop_nd   = min(pop_maxn, max(50, opts.pop_init));
pop_minn = max(20, opts.pop_min);

% ======================= 3. MODULES & UCB ================================
n_builtin = 80;
custom_modules = opts.custom_modules;
if isa(custom_modules, 'function_handle'), custom_modules = {custom_modules}; end
n_custom = numel(custom_modules);
modules = n_builtin + n_custom;
builtin_ids = unique(round(opts.modules(:)'));
if any(builtin_ids < 3 | builtin_ids > n_builtin)
    error('REvo:badModules', 'options.modules may only hold built-in module IDs 3..%d.', n_builtin);
end
evo_mods_active = [builtin_ids, n_builtin + (1:n_custom)];
if isempty(evo_mods_active)
    error('REvo:noModules', 'No modules enabled: set options.modules or options.custom_modules.');
end
module_names = module_catalog();
for c = 1:n_custom
    module_names{n_builtin + c} = sprintf('custom %d: %s', c, func2str(custom_modules{c}));
end

% Module families compete for each generation's candidates (probability
% matching on their success rates); inside a family the bandit picks modules.
[family_names, family_ids] = module_families(n_builtin, n_custom);
keep_f = cellfun(@(ids) any(ismember(ids, evo_mods_active)), family_ids);
family_names = family_names(keep_f);
family_ids = cellfun(@(ids) ids(ismember(ids, evo_mods_active)), family_ids(keep_f), 'UniformOutput', false);
n_fam = numel(family_ids);
use_families = logical(opts.module_families) && n_fam > 1;
fam_pmin = min(opts.family_pmin, 1 / n_fam);
fam_P = ones(1, n_fam) / n_fam;          % share of the candidates per family
fam_win = max(1, round(opts.family_window));   % generations a family's success rate looks back
fam_hist_s = zeros(0, n_fam);            % credited successes per generation and family
fam_hist_n = zeros(0, n_fam);            % trials per generation and family
fam_from = ones(1, n_fam);               % first generation each family's estimate uses
fam_cusum = zeros(2, n_fam);             % change detectors: rate halved / doubled
fam_changes = zeros(0, 2);               % [generation, family] of detected changes
fam_grad = find(strcmp(family_names, 'gradient'));
if isempty(fam_grad) || ~use_families, fam_grad = 0; end
aux_cost = 0; aux_gain = 0;              % gradient, quasi-Newton and polish evaluations / gains
credit_size = logical(opts.credit_size);   % (experiment) phase credit = improvement / population spread
pop_spread = 1;                          % population median minus best (the phase's credit unit)
mod_family = zeros(1, modules);
for f = 1:n_fam, mod_family(family_ids{f}) = f; end
fam_trace = zeros(0, n_fam);             % family shares per generation
mod_trials = zeros(1, modules);          % trials per module (whole run)
mod_credit = zeros(1, modules);          % credited successes per module (whole run)
mod_trials0 = mod_trials; mod_credit0 = mod_credit;   % their values when the population phase began
soft_resets = zeros(0, 1);               % generations of the stall-triggered soft resets
stall_ref = 0;                           % stall checks look back no further than this generation
stall_streak = 0;                        % consecutive stalls
% Modules that take a population member as their target and compete with it
% one-to-one: L-SHADE always, the DE family's module 44 in the population phase.
parent_mods = intersect([51 21 22 32 44], evo_mods_active);
pop_phase = false;                       % population phase (after a repeated stall)
pop_n0 = 0; pop_evals0 = 0;
pop_start = NaN;                         % generation at which the population phase started
last_aux_evals = 0;                      % evaluations at the last gradient refresh

best_x = clip_bounds(x0, lb, ub);
fmin = fcols(best_x');
evals = 1; iter = 0; t_start = tic;

% ======================= 4. SHARED STATE =================================
m_adam = zeros(1,dim); v_adam = zeros(1,dim); grad_signed = zeros(1,dim);
C = eye(dim); sqrt_C = eye(dim); has_cov = false;
coord_sigma = ones(1,dim) * 0.05;
sensitive_dims = 1:min(dim, max(5, ceil(0.2*dim)));
T0_sa = 1;
stag_counter = 0;
grad_sq_acc = ones(1,dim)*1e-6;   % Fisher-information diagonal proxy
C_neg_dir = [];                   % main direction of the worst archive members
lm_dirs = [];
shade_jso = strcmpi(opts.shade_variant, 'jso'); % module 51 runs jSO or plain L-SHADE
shade_H = 6 - shade_jso;                       % memory size (jSO: 5)
lshade_MF = (0.5 - 0.2 * shade_jso) * ones(1, shade_H);   % success-history memories of F and CR
lshade_MCR = (0.5 + 0.3 * shade_jso) * ones(1, shade_H);  % (L-SHADE 0.5/0.5, jSO 0.3/0.8)
if shade_jso, lshade_MF(end) = 0.9; lshade_MCR(end) = 0.9; end
shade_frac = 0;                                % share of the budget used in the population phase
shade_slot = 1;                                % memory entry updated next
shade_next = ones(K_islands, 1);               % next parent slot per island (each in turn)
succ_F = []; succ_CR = []; succ_dF = [];       % successes since the last memory update
shade_trials = 0;                              % module-51 trials since the last memory update
% In the population phase the DE modules become adaptive too: F and CR from
% their own success-history memory, updated as L-SHADE's.
de_ids = intersect([21 22 32 44], evo_mods_active);
% The DE family evolves the phase population only through module 44
% (current-to-pbest/1 with the crossover in the population's eigenbasis).
% Modules 21, 22 and 32 win credit there with greedy one-to-one successes
% that cost the population its spread, which hurts on rugged problems; they
% keep their trials outside the phase.
phase_drop = [21 22 32];
de_MF = lshade_MF; de_MCR = lshade_MCR; de_slot = 1;
de_sF = []; de_sCR = []; de_sdF = [];          % DE successes since the last memory update
de_trials = 0;                                 % adaptive DE trials since the last memory update
shade_arch = zeros(0, dim);                    % parents replaced by module-51 trials (all islands)
island_quiet = zeros(K_islands, 1);            % generations since an island's archive improved
last_module = evo_mods_active(randi(numel(evo_mods_active), K_islands, 1));
last_module = last_module(:);
last_candidate = repmat(best_x, K_islands, 1);
flag_imp = -1;
batch_best_x = best_x;
stop_reason = '';
trace_fmin = []; trace_evals = [];
trace_pmed = [];                  % median archive value per generation

% The population phase pays off only with enough budget, so its population
% ramps with the expected budget: full size at pop_ramp evaluations per
% dimension or more, proportionally smaller below that.
budget_est = min(maxevals, maxiter * pop_nd);
pop_beta = min(1, budget_est / (opts.pop_ramp * dim));

% Evaluation archive for the surrogate
eval_archive_X = []; eval_archive_F = [];

% ======================= 5. ISLAND MODEL =================================
dim_refset = max(4, round(opts.refset_size));
init_spread = 0.1 * max(1, abs(best_x));

ucb_rewards = zeros(K_islands, modules);
ucb_counts  = ones(K_islands, modules);
island_best_x = repmat(best_x, K_islands, 1);
island_fmin   = inf(K_islands, 1);
island_fmin(1)= fmin;
refsets     = cell(K_islands, 1);
refset_vals = cell(K_islands, 1);

prev = opts.info;
if ~isempty(prev)
    prev_x = prev.best_x(:)';
    if numel(prev_x) ~= dim
        error('REvo:infoSize', 'options.info belongs to a %d-variable problem; this one has %d.', ...
            numel(prev_x), dim);
    end
    if prev.fmin < fmin
        x_prev = clip_bounds(prev_x, lb, ub);
        if isequal(x_prev, prev_x)
            best_x = x_prev; fmin = prev.fmin;
        else
            f_prev = fcols(x_prev'); evals = evals + 1;
            if f_prev < fmin, best_x = x_prev; fmin = f_prev; end
        end
    end
    hist_pos = prev.hist_pos; hist_fmin = prev.hist_fmin(:);
    hist_best_mod      = field_or_empty(prev, 'hist_best_mod');
    hist_best_mod_iter = field_or_empty(prev, 'hist_best_mod_iter');
    hist_imp_mod       = field_or_empty(prev, 'hist_imp_mod');
    hist_imp_iter      = field_or_empty(prev, 'hist_imp_iter');
    if fmin < hist_fmin(end)
        hist_pos = [hist_pos; best_x]; hist_fmin = [hist_fmin; fmin];
    end
    island_best_x = repmat(best_x, K_islands, 1); island_fmin(:) = fmin;

    old_ref = clip_bounds(prev.refset, lb, ub); old_rv = prev.refset_vals(:);
    n_old = size(old_ref, 1);
    chunk = max(1, floor(n_old / K_islands));
    for k = 1:K_islands
        if k < K_islands, idx_k = ((k-1)*chunk+1):min(k*chunk, n_old);
        else, idx_k = ((k-1)*chunk+1):n_old; end
        R = old_ref(idx_k,:); RV = old_rv(idx_k);
        if size(R,1) > dim_refset
            [~, o] = sort(RV); o = o(1:dim_refset);
            R = R(o,:); RV = RV(o);
        elseif size(R,1) < dim_refset
            need = dim_refset - size(R,1);
            R = [R; sample_points(need, best_x, lb, ub, has_box, init_spread)]; %#ok<AGROW>
            RV = [RV; inf(need,1)]; %#ok<AGROW>
        end
        refsets{k} = R; refset_vals{k} = RV;
    end

    % Learned search geometry from the previous run
    if isfield(prev, 'C') && isequal(size(prev.C), [dim dim]) && all(isfinite(prev.C(:))) ...
            && ~isequal(prev.C, eye(dim))
        C = (prev.C + prev.C') / 2;
        [VC, DC] = eig(C); dc = max(diag(DC), 1e-10);
        C = VC*diag(dc)*VC'; sqrt_C = VC*diag(sqrt(dc)); has_cov = true;
    end
    if isfield(prev, 'coord_sigma') && numel(prev.coord_sigma) == dim
        coord_sigma = max(prev.coord_sigma(:)', 1e-8);
    end
else
    hist_pos = best_x; hist_fmin = fmin;
    hist_best_mod = [];
    hist_best_mod_iter = [];
    hist_imp_mod = [];
    hist_imp_iter = [];
    for k = 1:K_islands
        refsets{k} = [best_x; sample_points(dim_refset-1, best_x, lb, ub, has_box, init_spread)];
        refset_vals{k} = inf(dim_refset,1); refset_vals{k}(1) = fmin;
    end
end

% ======================= 6. MAIN LOOP ====================================
while true
    if fmin <= target_f,         stop_reason = 'target_f'; break; end
    if evals >= maxevals,        stop_reason = 'maxevals'; break; end
    if iter >= maxiter,          stop_reason = 'maxiter';  break; end
    if toc(t_start) >= max_time, stop_reason = 'max_time'; break; end

    % Plateau detection for adaptive exploitation/exploration control.
    rel_recent_imp = inf;
    if numel(hist_fmin) > 3
        f_recent = min(hist_fmin(max(1,end-4):end));
        rel_recent_imp = abs(hist_fmin(end) - f_recent) / max(1, abs(hist_fmin(end)));
    end
    flat_grad = mean(abs(grad_signed)) < grad_tol;
    near_converged = (flat_grad || (rel_recent_imp < improve_tol)) && (stag_counter >= 4);
    hard_stag = stag_counter >= max(6, round(0.08 * T_stag_max));

    % --- Population size adjustment ---
    if flag_imp == 0 && iter > 0
        if near_converged
            pop_nd = max(pop_minn, floor(pop_nd * 0.97));
        else
            pop_nd = min(pop_maxn, ceil(pop_nd * 1.02));
        end
    elseif flag_imp == 1
        if near_converged
            pop_nd = max(pop_minn, floor(pop_nd * 0.92));
        else
            pop_nd = max(pop_minn, floor(pop_nd * 0.96));
        end
    end
    if hard_stag && ~near_converged
        pop_nd = min(pop_maxn, max(pop_minn, ceil(pop_nd * 1.01)));
    end

    % --- Stalls: soft reset of the module choice, then the population phase ---
    % A stall (less than stall_tol relative progress over stall_window
    % generations; in the population phase the population's median must
    % have stalled too, not only its best) soft-resets the selection: the
    % families' success records are forgotten and the module statistics
    % decay, so every family and module gets tried again. If the next
    % stall_window generations stall as well, the archives are replaced by a
    % fresh, larger population (18*dim in total, scaled down for small
    % budgets) for the rest of the run: every member gets one trial per
    % generation from a module of the competing families, and the archives
    % shrink linearly to one member each as the budget runs out (L-SHADE's
    % population size reduction). Migration, micro/warm restarts, mass
    % injection and surrogate pre-screening pause in this phase: they
    % re-inject or discard points and break the one-to-one selection.
    % Gradient work is limited to ~10% of the budget.
    stalled = false;
    if use_families && iter > stall_ref + stall_window
        f_then = trace_fmin(iter - stall_window);
        stalled = (f_then - fmin) <= stall_tol * max(abs(f_then), 1e-12);
        if pop_phase
            m_then = trace_pmed(iter - stall_window);
            stalled = stalled && (m_then - trace_pmed(iter)) <= stall_tol * max(abs(m_then), 1e-12);
        end
        stall_streak = stalled * (stall_streak + 1);
    end
    if iter == 0                           % handed over after repeated stalls: the phase starts at once
        stalled = true; stall_streak = 2;
    end
    if stalled
        stall_ref = iter;
        soft_resets(end+1, 1) = iter + 1; %#ok<AGROW>
        fam_from(:) = iter + 1; fam_cusum(:) = 0; fam_P(:) = 1 / n_fam;
        ucb_counts(:, evo_mods_active) = max(1, 0.2 * ucb_counts(:, evo_mods_active));
        ucb_rewards(:, evo_mods_active) = 0.2 * ucb_rewards(:, evo_mods_active);
        if disp_freq > 0 && iter > 0
            fprintf('REvo: generation %d: progress stalled -> module choice soft-reset\n', iter + 1);
        end
        if ~pop_phase && stall_streak >= 2 && ~isempty(parent_mods)
            pop_phase = true;
            pop_start = iter + 1;
            mod_trials0 = mod_trials; mod_credit0 = mod_credit;
            beta_now = min(pop_beta, min(maxevals - evals, (maxiter - iter) * pop_nd) / (opts.pop_ramp * dim));
            np_full = opts.pop_np * dim;
            if shade_jso, np_full = 25 * log(dim) * sqrt(dim); end      % jSO population size
            pop_n0 = max(dim_refset, round(np_full * beta_now / K_islands));
            pop_evals0 = evals;
            % A fresh population, as L-SHADE starts: uniform in the box, with
            % the best point kept once. Members of the converged core archives
            % would pull every p-best step into the current basin.
            for k = 1:K_islands
                n_new = pop_n0 - (k == 1);
                if has_box
                    Xn = lb + rand(n_new, dim) .* (ub - lb);
                else
                    Xn = sample_points(n_new, best_x, lb, ub, false, 10 * init_spread);
                end
                fn_new = fcols(Xn');
                evals = evals + n_new;
                if k == 1
                    refsets{k} = [best_x; Xn]; refset_vals{k} = [fmin; fn_new(:)];
                else
                    refsets{k} = Xn; refset_vals{k} = fn_new(:);
                end
            end
            shade_arch = zeros(0, dim);
            if disp_freq > 0
                fprintf('REvo: population phase: %d members in %d islands\n', pop_n0 * K_islands, K_islands);
            end
        end
    end
    if pop_phase
        % linear reduction of the archives over the remaining evaluations
        frac = min(1, (evals - pop_evals0) / max(1, maxevals - pop_evals0));
        shade_frac = frac;
        n_t = max(1, round(pop_n0 - (pop_n0 - 1) * frac));
        for k = 1:K_islands
            if size(refsets{k}, 1) > n_t
                [~, o_k] = sort(refset_vals{k});
                o_k = [1; setdiff(o_k(1:n_t), 1, 'stable')];    % row 1 (island 1: the global best) stays
                o_k = o_k(1:n_t);
                refsets{k} = refsets{k}(o_k, :); refset_vals{k} = refset_vals{k}(o_k);
            end
        end
    end

    pop_core = pop_nd;
    pop_per_island = ceil(pop_core / K_islands);
    if pop_phase                       % one trial per member and generation
        pop_per_island = size(refsets{1}, 1);
        pop_core = pop_per_island * K_islands;
    end

    if pop_phase && credit_size
        all_v = vertcat(refset_vals{:});
        pop_spread = max(median(all_v) - fmin, 1e-12 * max(1, abs(fmin)));
    end

    % --- Gradient estimate (shared) ---
    qn_imp = false;
    aux_ok = ~pop_phase || evals - last_aux_evals >= 10 * grad_evals.(grad_mode);   % <= ~10% of the budget
    if (iter == 0 || mod(iter, grad_refresh) == 0) && aux_ok
        last_aux_evals = evals;
        [g_new, ev_used] = gradient_at(best_x);
        grad_signed = sanitize_gradient(g_new, dim, opts.grad_clip);
        evals = evals + ev_used;
        aux_cost = aux_cost + ev_used;

        % --- Quasi-Newton steps from the fresh gradient ---
        % Successive gradients at the incumbent give secant pairs for an
        % L-BFGS model; its step is line-searched in one batch. While the
        % steps keep paying off, a few more follow (each with a new gradient).
        if use_qn
            for b = 1:qn_burst
                [qn, x_q, f_q, ev_q, good] = qn_step(qn, fcols, best_x, fmin, g_new, lb, ub);
                evals = evals + ev_q;
                aux_cost = aux_cost + ev_q;
                if f_q < fmin
                    aux_gain = aux_gain + gain_of(fmin - f_q);   % as a module trial that improves the best
                    fmin = f_q; best_x = x_q; qn_imp = true;
                    hist_pos = [hist_pos; best_x]; hist_fmin = [hist_fmin; fmin]; %#ok<AGROW>
                    hist_imp_mod(end+1,1) = -3; %#ok<AGROW>
                    hist_imp_iter(end+1,1) = iter; %#ok<AGROW>
                end
                if ~good || b == qn_burst || evals >= maxevals || fmin <= target_f, break; end
                [g_new, ev_used] = gradient_at(best_x);
                grad_signed = sanitize_gradient(g_new, dim, opts.grad_clip);
                evals = evals + ev_used;
                aux_cost = aux_cost + ev_used;
            end
        end
    end

    % --- Sensitivity-aware subspace ---
    if mod(iter, T_sens) == 0 || iter == 0
        [~, si] = sort(abs(grad_signed), 'descend');
        sensitive_dims = si(1:min(dim, max(5, ceil(0.2*dim))));
    end

    % --- Coordinate sigma adaptation ---
    if size(hist_pos,1) > 2
        recent_delta = abs(hist_pos(end,:) - hist_pos(max(1,end-1),:));
        coord_sigma = 0.9*coord_sigma + 0.1*max(recent_delta, 1e-8);
        coord_sigma = max(coord_sigma, 1e-8);
    end

    % --- Meta-parameters (shared) ---
    params = struct();
    params.pulsemax = 0.3; params.pulsemin = 0;
    if size(hist_pos,1) > 2
        d_hist = diff(hist_pos, 1, 1);
        step_abs = abs(d_hist);
        step_norms = vecnorm(d_hist, 2, 2);
        nz_steps = step_norms(step_norms > 0);
        if isempty(nz_steps), step_scale = 1;
        else, step_scale = median(nz_steps); end
        params.speed = min(step_norms' ./ max(step_scale, 1e-12), 10);

        step_abs(~isfinite(step_abs)) = params.pulsemin;
        step_abs = min(max(step_abs, params.pulsemin), params.pulsemax * 2);
        ppr_mean_raw = mean(step_abs, 1);
        ppr_std_raw  = std(step_abs, 0, 1);
        ppr_floor = max(params.pulsemin, 1e-8);
        ppr_cap = params.pulsemax * 2;
        params.ppr_mean = min(max(ppr_mean_raw, ppr_floor), ppr_cap);
        params.ppr_std  = min(max(ppr_std_raw, 0.1 * params.ppr_mean), ppr_cap);
    else
        params.ppr_mean = ones(1,dim)*(params.pulsemax/2);
        params.ppr_std  = 0.5*params.ppr_mean;
        params.speed = zeros(1,dim);
    end
    params.mean_pmf = 1/dim;
    params.gradjc = abs(grad_signed)/(sum(abs(grad_signed))+1e-12);

    % History subsampling
    num_hist = size(hist_pos,1);
    if num_hist > 4
        hist_budget = min(num_hist, max(24, min(200, 4 * dim)));
        recent_keep = min(num_hist, max(8, ceil(0.4 * hist_budget)));
        old_keep = max(0, hist_budget - recent_keep);

        idx_recent = (num_hist - recent_keep + 1):num_hist;
        if old_keep > 0 && (num_hist - recent_keep) >= 1
            idx_old = round(linspace(1, num_hist - recent_keep, old_keep));
        else
            idx_old = [];
        end

        hist_fmin_safe = hist_fmin(1:num_hist);
        hist_fmin_safe(~isfinite(hist_fmin_safe)) = inf;
        [~, idx_best_hist] = min(hist_fmin_safe);

        idx_h = unique([idx_old(:); idx_recent(:); idx_best_hist; num_hist]);
        if numel(idx_h) > hist_budget
            idx_h = idx_h(round(linspace(1, numel(idx_h), hist_budget)));
        end
        hist_pos_iter = hist_pos(idx_h,:); hist_fmin_iter = hist_fmin(idx_h);
    else
        hist_pos_iter = hist_pos; hist_fmin_iter = hist_fmin;
    end
    params.hist_pos = hist_pos_iter; params.hist_fmin = hist_fmin_iter;
    params.hist_last = hist_pos(end,:);
    params.besttemp = batch_best_x;

    % Search-geometry state
    params.C = C; params.sqrt_C = sqrt_C; params.has_cov = has_cov;
    params.sensitive_dims = sensitive_dims;
    params.coord_sigma = coord_sigma;
    params.lb = lb; params.ub = ub; params.has_box = has_box;
    params.grad_sq_acc = grad_sq_acc;
    params.C_neg_dir = C_neg_dir;
    nat_dir = grad_signed;
    if has_cov, nat_dir = ((C + 1e-6 * eye(dim)) \ grad_signed')'; end
    if norm(nat_dir) > 0, nat_dir = nat_dir / norm(nat_dir); end
    params.nat_dir = nat_dir;
    params.m_adam = m_adam; params.v_adam = v_adam;
    params.mutation_floor = opts.mutation_floor;
    params.continuity_alpha = continuity_alpha;
    params.softcap_obj = softcap_obj;
    params.penalty_threshold = penalty_threshold;
    params.sres_pf = sres_pf;
    params.surrogate_lcb_kappa = surrogate_lcb_kappa;
    params.iter = iter;
    params.maxiter = maxiter;
    params.stag_counter = stag_counter;
    params.lm_dirs = lm_dirs;
    params.custom_modules = custom_modules;
    if size(eval_archive_X,1) > 400
        idx_a = round(linspace(1, size(eval_archive_X,1), 400));
        params.archive_X = eval_archive_X(idx_a,:);
        params.archive_F = eval_archive_F(idx_a);
    else
        params.archive_X = eval_archive_X;
        params.archive_F = eval_archive_F;
    end

    % --- Generate candidates per island ---
    gen_mult = 1;
    if use_surrogate && ~pop_phase && iter > surr_warmup && size(eval_archive_X,1) > 100
        gen_mult = 1.5;
    end
    total_gen = ceil(pop_per_island * K_islands * gen_mult);
    g = zeros(total_gen, dim);
    gen_by = zeros(total_gen, 1);
    island_assign = zeros(total_gen, 1);
    gen_F = nan(total_gen, 1);
    gen_CR = nan(total_gen, 1);
    gen_parent = nan(total_gen, 1);     % refset slot a module-51 trial competes with
    gi = 0;

    % All islands' refsets form one population for module 51's donors
    pool_X = vertcat(refsets{:}); pool_V = vertcat(refset_vals{:});
    [pool_X, iu] = unique(pool_X, 'rows', 'stable'); pool_V = pool_V(iu);   % the best sits in every island
    [~, pool_ord] = sort(pool_V);
    params.pool_X = pool_X;
    p_best = 0.11; if shade_jso, p_best = 0.25 - 0.125 * shade_frac; end
    params.pool_best = pool_X(pool_ord(1:min(numel(pool_V), max(2, round(p_best * numel(pool_V))))), :);
    params.shade_jso = shade_jso; params.shade_frac = shade_frac;
    if pop_phase
        params.de_MF = de_MF; params.de_MCR = de_MCR;
        if ismember(44, de_ids)
            % eigenbasis of the better half of the population (CoBiDE, EA4eig)
            half = pool_X(pool_ord(1:ceil(numel(pool_V) / 2)), :);
            if size(half, 1) < 2
                params.eig_B = eye(dim);
            else
                [params.eig_B, ~] = eig(cov(half));
            end
        end
    end

    for k = 1:K_islands
        n_gen_k = ceil(pop_per_island * gen_mult);
        refset_k = refsets{k}; rv_k = refset_vals{k};
        params.refset_vals_k = rv_k;
        params.lshade_MF_k = lshade_MF;
        params.lshade_MCR_k = lshade_MCR;
        params.shade_arch_k = shade_arch;
        evo_mods_iter = evo_mods_active;

        % Softmax over UCB scores; the temperature anneals with iter/maxiter.
        tu = max(1, sum(ucb_counts(k, evo_mods_iter)));
        ucb_sc = (ucb_rewards(k,evo_mods_iter)./ucb_counts(k,evo_mods_iter)) + ...
            c_ucb*sqrt(2*log(tu)./ucb_counts(k,evo_mods_iter));
        tau_sel = max(0.15, 1 - iter/maxiter);
        probs_ucb = exp((ucb_sc - max(ucb_sc)) ./ tau_sel);
        cum_probs = cumsum(probs_ucb) ./ max(sum(probs_ucb), 1e-12);
        p_explore = 0.08;
        if hard_stag, p_explore = hard_stag_explore;
        elseif near_converged, p_explore = max(p_explore, 0.12); end
        if use_families
            % the same UCB softmax, restricted to each family's modules; in
            % the population phase the modules' own credit since the phase
            % began (squared, as for the family shares)
            mods_sel = evo_mods_iter;
            if pop_phase && ismember(44, evo_mods_iter)
                mods_sel = evo_mods_iter(~ismember(evo_mods_iter, phase_drop));
            end
            fam_of_iter = mod_family(mods_sel);
            fam_cum = cell(1, n_fam);
            for f = 1:n_fam
                if pop_phase
                    ids_f = mods_sel(fam_of_iter == f);
                    tr = mod_trials(ids_f) - mod_trials0(ids_f);
                    cr = mod_credit(ids_f) - mod_credit0(ids_f);
                    pf = ((cr + 2 * sum(cr) / max(1, sum(tr))) ./ (tr + 2) + 1e-12).^2;
                else
                    pf = probs_ucb(fam_of_iter == f);
                end
                fam_cum{f} = cumsum(pf) ./ max(sum(pf), 1e-300);
            end
            fam_cumP = cumsum(fam_P);
        end

        for i = 1:n_gen_k
            gi = gi + 1;
            if gi > size(g,1), gi = gi - 1; break; end

            inertia_eff = module_inertia;
            if hard_stag, inertia_eff = 0.40 * module_inertia; end
            if smooth_modules && ~pop_phase && rand < inertia_eff
                pos = find(evo_mods_iter == last_module(k), 1);
                if isempty(pos)
                    chosen_id = evo_mods_iter(randi(numel(evo_mods_iter)));
                else
                    pos = min(numel(evo_mods_iter), max(1, pos + randi([-1, 1])));
                    chosen_id = evo_mods_iter(pos);
                end
            elseif use_families
                f = find(rand <= fam_cumP, 1);
                if isempty(f), f = n_fam; end
                fam_mods = mods_sel(fam_of_iter == f);
                if rand < p_explore
                    chosen_id = fam_mods(randi(numel(fam_mods)));
                else
                    bi = find(rand <= fam_cum{f}, 1);
                    if isempty(bi), bi = numel(fam_mods); end
                    chosen_id = fam_mods(bi);
                end
            elseif rand < p_explore
                chosen_id = evo_mods_iter(randi(numel(evo_mods_iter)));
            else
                bi = find(rand <= cum_probs, 1);
                if isempty(bi), bi = numel(evo_mods_iter); end
                chosen_id = evo_mods_iter(bi);
            end

            gen_by(gi) = chosen_id;
            island_assign(gi) = k;
            params_temp = params;
            if chosen_id == 51 || (pop_phase && ismember(chosen_id, parent_mods))
                % the island's members are the parents in turn
                shade_next(k) = mod(shade_next(k), size(refset_k, 1)) + 1;
                params_temp.parent_slot = shade_next(k);
            end
            [cand, Fi, CRi, Pi] = execute_module(chosen_id, best_x, refset_k, grad_signed, dim, params_temp);
            gen_parent(gi) = Pi;

            % Occasional chained double step along the module's own direction
            % (not for trials that compete with a parent)
            if isnan(Pi) && rand < 0.05 && iter > 5 && numel(params.hist_fmin) >= 2
                params_temp.hist_pos(end+1,:) = cand;
                params_temp.hist_last = cand;
                params_temp.hist_fmin(end+1) = params.hist_fmin(end) - ...
                    (params.hist_fmin(end-1) - params.hist_fmin(end));
                flag = 1;
                while flag
                    [cand, ~, ~] = execute_module(chosen_id, 0.3*cand + best_x*0.7, refset_k, ...
                        grad_signed, dim, params_temp);
                    params_temp.hist_pos(end+1,:) = cand;
                    params_temp.hist_last = cand;
                    params_temp.hist_fmin(end+1) = params_temp.hist_fmin(end) - ...
                        (params_temp.hist_fmin(end-1) - params_temp.hist_fmin(end));
                    if rand < 0.5, flag = 0; end
                end
            end

            if smooth_modules && isnan(Pi)
                do_cont = true;
                cont_a = continuity_alpha;
                mem_mix = 0.20;
                smooth_gain = 0.65 + 0.35 * min(1, stag_counter / max(1, T_stag_max));
                step_env = max(params.pulsemin, 0.5 * params.ppr_mean + 0.5 * params.coord_sigma);
                step_env = max(step_env, cont_step_floor);
                anchor = best_x;

                if adaptive_continuity
                    if hard_stag
                        [~, isrt] = sort(rv_k);
                        e_pick = isrt(randi(min(3, numel(isrt))));
                        anchor = 0.7 * best_x + 0.3 * refset_k(e_pick,:);
                        cont_a = 0.20 * continuity_alpha;
                        mem_mix = 0.05;
                        smooth_gain = 1.40;
                        if stag_counter >= continuity_off_stag
                            do_cont = false;
                        end
                    elseif near_converged
                        cont_a = 0.70 * continuity_alpha;
                        mem_mix = 0.12;
                        smooth_gain = 1.00;
                    end
                end

                if do_cont
                    step_env = step_env * smooth_gain;
                    cand = continuous_step(cand, anchor, step_env, cont_a);
                    cand = (1-mem_mix) * cand + mem_mix * last_candidate(k,:);
                elseif hard_stag
                    cand = cand + 0.5 * cont_step_floor * randn(1,dim);
                end
            end

            if any(~isfinite(cand))
                cand = best_x + 1e-4 * randn(1, dim);
            end
            cand = clip_bounds(cand, lb, ub);
            g(gi,:) = cand;
            gen_F(gi) = Fi;
            gen_CR(gi) = CRi;
            last_candidate(k,:) = cand;
            last_module(k) = chosen_id;
        end
    end
    g = g(1:gi,:); gen_by = gen_by(1:gi); island_assign = island_assign(1:gi);
    gen_F = gen_F(1:gi); gen_CR = gen_CR(1:gi); gen_parent = gen_parent(1:gi);

    % --- Surrogate pre-screening ---
    if gen_mult > 1 && size(eval_archive_X,1) > 50
        surr_pred = rbf_predict_batch(g, eval_archive_X, eval_archive_F, 30);
        [~, si_surr] = sort(surr_pred);
        keep_idx = si_surr(1:min(pop_core, size(g,1)));
        g = g(keep_idx,:); gen_by = gen_by(keep_idx); island_assign = island_assign(keep_idx);
        gen_F = gen_F(keep_idx); gen_CR = gen_CR(keep_idx); gen_parent = gen_parent(keep_idx);
    end

    % --- Evaluation: the whole generation in ONE batch ---
    vals = fcols(g');
    evals = evals + size(g,1);
    iter = iter + 1;

    % Surrogate archive: keep the elite plus a spread of the rest
    eval_archive_X = [eval_archive_X; g]; eval_archive_F = [eval_archive_F; vals]; %#ok<AGROW>
    if size(eval_archive_X,1) > max_eval_archive
        n_elite = round(0.15 * max_eval_archive);
        [~, srt] = sort(eval_archive_F);
        keep_e = srt(1:n_elite);
        idx_rest = srt(n_elite+1:end);
        [~, sn] = sort(sum(eval_archive_X(idx_rest,:).^2, 2));
        keep_r = idx_rest(sn(round(linspace(1, numel(sn), max_eval_archive - n_elite))));
        keep_all = [keep_e; keep_r];
        eval_archive_X = eval_archive_X(keep_all,:);
        eval_archive_F = eval_archive_F(keep_all);
    end

    vals_soft = soft_cap(vals, softcap_obj);
    score_vals = sres_score(vals, penalty_threshold, softcap_obj, sres_pf);
    [~, ord_batch] = sortrows([score_vals, vals], [1 2]);
    batch_min_idx = ord_batch(1);
    batch_min_v = vals(batch_min_idx);
    batch_fmin = min(vals_soft);
    batch_best_x = g(batch_min_idx,:);

    % --- SA temperature update ---
    if iter == 1
        n_top = max(5, min(numel(score_vals), ceil(0.15 * numel(score_vals))));
        score_sorted = sort(score_vals);
        top_scores = score_sorted(1:min(n_top, numel(score_sorted)));
        T0_sa = max(median(abs(top_scores - top_scores(1))), 1e-8);
        T0_sa = min(T0_sa, max(1e-6, 0.05 * max(1, abs(fmin))));
        T_sa = T0_sa;
    else
        T_sa = max(T0_sa / (1 + sa_cooling * iter), 1e-12);
    end

    % --- Per-island archive update: SRES-style score + SA acceptance ---
    fam_try = zeros(1, n_fam); fam_succ = zeros(1, n_fam); fam_best = zeros(1, n_fam);
    % successful module-51 parameters accumulate until a population's worth of trials
    for k = 1:K_islands
        island_quiet(k) = island_quiet(k) + 1;     % reset by any improvement of the archive
        idx_k = find(island_assign == k);
        if isempty(idx_k), continue; end
        vals_k = vals(idx_k); g_k = g(idx_k,:); gen_by_k = gen_by(idx_k);
        F_k = gen_F(idx_k); CR_k = gen_CR(idx_k); P_k = gen_parent(idx_k);

        ref_score_k = sres_score(refset_vals{k}, penalty_threshold, softcap_obj, sres_pf);
        val_score_k = sres_score(vals_k, penalty_threshold, softcap_obj, sres_pf);

        % Mass-based diversity injection (80% probability)
        if ~pop_phase && rand < 0.80 && numel(vals_k) > 1
            M = mass_top15(val_score_k, 0.90);
            ids2 = roulette(M);
            [~, ci] = min(sum((refsets{k} - g_k(ids2,:)).^2, 2));
            if val_score_k(ids2) < ref_score_k(ci)
                refsets{k}(ci,:) = g_k(ids2,:);
                refset_vals{k}(ci) = vals_k(ids2);
                ref_score_k(ci) = val_score_k(ids2);
            end
        end

        % Crowding replacement with guarded SA acceptance
        for i = 1:numel(vals_k)
            mid = gen_by_k(i);
            ucb_counts(k, mid) = ucb_counts(k, mid) + 1;
            fi = mod_family(mid);
            fam_try(fi) = fam_try(fi) + 1;
            mod_trials(mid) = mod_trials(mid) + 1;
            credit0 = fam_succ(fi);
            if vals_k(i) < fmin, fam_best(fi) = fam_best(fi) + 1; end
            if vals_k(i) < fmin
                ucb_rewards(k, mid) = ucb_rewards(k, mid) + 1.0;
            elseif val_score_k(i) < min(val_score_k) * 1.005
                ucb_rewards(k, mid) = ucb_rewards(k, mid) + 0.2;
            elseif vals_k(i) < batch_fmin * 1.05
                ucb_rewards(k, mid) = ucb_rewards(k, mid) + 0.03;
            end

            % Trials with a parent (module 51; the DE modules in the population
            % phase): one-to-one selection against it
            if isfinite(P_k(i))
                ci = P_k(i);
                is_shade = mid == 51;
                is_de = ~is_shade && isfinite(CR_k(i));     % adaptive DE trial (population phase)
                shade_trials = shade_trials + is_shade;
                de_trials = de_trials + is_de;
                if vals_k(i) <= refset_vals{k}(ci)
                    if vals_k(i) < refset_vals{k}(ci)
                        dF = min(refset_vals{k}(ci), realmax) - vals_k(i);
                        if is_shade
                            succ_F(end+1,1) = F_k(i); %#ok<AGROW>
                            succ_CR(end+1,1) = CR_k(i); %#ok<AGROW>
                            succ_dF(end+1,1) = dF; %#ok<AGROW>
                            shade_arch(end+1,:) = refsets{k}(ci,:); %#ok<AGROW>
                        elseif is_de
                            de_sF(end+1,1) = F_k(i); %#ok<AGROW>
                            de_sCR(end+1,1) = CR_k(i); %#ok<AGROW>
                            de_sdF(end+1,1) = dF; %#ok<AGROW>
                        end
                        island_quiet(k) = 0;
                        fam_succ(fi) = fam_succ(fi) + (1 - pop_phase) + pop_phase * gain_of(dF);
                    end
                    refsets{k}(ci,:) = g_k(i,:);
                    refset_vals{k}(ci) = vals_k(i);
                    ref_score_k(ci) = val_score_k(i);
                end
                mod_credit(mid) = mod_credit(mid) + fam_succ(fi) - credit0;
                continue
            end
            if pop_phase
                % In the population phase every trial competes with the point
                % it was made from. The other modules work from the best, so
                % they succeed only by improving it (and then replace it); they
                % cannot fill the population with copies of the best's basin.
                if vals_k(i) < fmin, fam_succ(fi) = fam_succ(fi) + gain_of(fmin - vals_k(i)); end
                mod_credit(mid) = mod_credit(mid) + fam_succ(fi) - credit0;
                continue
            end

            [~, ci] = min(sum((refsets{k} - g_k(i,:)).^2, 2));
            delta_score = val_score_k(i) - ref_score_k(ci);
            raw_improve = vals_k(i) < refset_vals{k}(ci);

            if delta_score < 0 || raw_improve
                accept = true;
            elseif delta_score < max(1e-10, sa_delta_frac * max(1, abs(ref_score_k(ci))))
                accept = rand < exp(-delta_score / max(T_sa, 1e-12));
            else
                accept = false;
            end

            if accept
                if raw_improve
                    island_quiet(k) = 0;
                    fam_succ(fi) = fam_succ(fi) + 1;
                end
                refsets{k}(ci,:) = g_k(i,:);
                refset_vals{k}(ci) = vals_k(i);
                ref_score_k(ci) = val_score_k(i);
            end
            mod_credit(mid) = mod_credit(mid) + fam_succ(fi) - credit0;
        end

        [mv_k, mi_k] = min(vals_k);
        if mv_k < island_fmin(k)
            island_fmin(k) = mv_k;
            island_best_x(k,:) = g_k(mi_k,:);
        end
    end

    % --- L-SHADE archive (2.6 x population) and memory: weighted Lehmer means ---
    arc_max = round((2.6 - 1.6 * shade_jso) * sum(cellfun(@(R) size(R, 1), refsets)));   % jSO: 1.0
    if size(shade_arch, 1) > arc_max
        shade_arch = shade_arch(randperm(size(shade_arch, 1), arc_max), :);
    end
    % One memory update per generation of each: a population's worth of trials
    n_pop = sum(cellfun(@(R) size(R, 1), refsets));
    if shade_trials >= n_pop
        [lshade_MF, lshade_MCR, shade_slot] = memory_update(lshade_MF, lshade_MCR, shade_slot, ...
            succ_F, succ_CR, succ_dF, shade_jso);
        succ_F = []; succ_CR = []; succ_dF = []; shade_trials = 0;
    end
    if de_trials >= n_pop
        [de_MF, de_MCR, de_slot] = memory_update(de_MF, de_MCR, de_slot, de_sF, de_sCR, de_sdF, shade_jso);
        de_sF = []; de_sCR = []; de_sdF = []; de_trials = 0;
    end

    % --- Family shares: probability matching on windowed success rates ---
    % A success is a candidate that beats the point it competes with: in the
    % core archives its parent or the nearest member, with a new best counting
    % 5; in the population phase its parent, or the best for the modules that
    % work from the best (with credit_size: the improvement in units of the
    % population's spread). Each family's rate covers its own window: the last
    % family_window generations, cut back to the current one when a change
    % detector (Page's CUSUM for a halved or doubled rate) fires for that
    % family, so each family forgets at its own pace. A family's share is
    % fam_pmin plus a part of the rest in proportion to its squared rate (a
    % family twice as successful gets four times the share; plain matching
    % lets many weak families add up), so no family locks the others out.
    if use_families
        credit = fam_succ + 5 * fam_best * ~pop_phase;
        if fam_grad > 0       % the gradient family pays for gradients, quasi-Newton and polish
            fam_try(fam_grad) = fam_try(fam_grad) + aux_cost;
            credit(fam_grad) = credit(fam_grad) + aux_gain;
        end
        aux_cost = 0; aux_gain = 0;
        r0 = family_rates();                       % before this generation
        fam_cusum(1,:) = max(0, fam_cusum(1,:) + 0.5 * r0 .* fam_try - log(2) * credit);
        fam_cusum(2,:) = max(0, fam_cusum(2,:) + log(2) * credit - r0 .* fam_try);
        changed = any(fam_cusum > 10, 1);
        fam_from(changed) = iter; fam_cusum(:, changed) = 0;
        fam_changes = [fam_changes; iter * ones(nnz(changed), 1), find(changed)']; %#ok<AGROW>
        fam_hist_s(iter, :) = credit; fam_hist_n(iter, :) = fam_try;
        rate = family_rates();
        fam_P = fam_pmin + (1 - n_fam * fam_pmin) * rate.^2 / sum(rate.^2);
    end
    fam_trace(end+1, :) = fam_P; %#ok<AGROW>

    % --- Discounted UCB ---
    if mod(iter, 20) == 0
        df = 0.85;
        ucb_counts(:,evo_mods_active) = max(ucb_counts(:,evo_mods_active)*df, 1);
        ucb_rewards(:,evo_mods_active) = ucb_rewards(:,evo_mods_active)*df;
        dormant = (ucb_rewards < 1e-4);
        if any(dormant(:))
            ucb_rewards(dormant) = 1e-3*rand(1, sum(dormant(:)));
        end
    end

    % --- Global best update ---
    flag_imp = 0;
    best_mod = gen_by(batch_min_idx);
    hist_best_mod(end+1,1) = best_mod; %#ok<AGROW>
    hist_best_mod_iter(end+1,1) = iter; %#ok<AGROW>
    if batch_min_v < fmin
        flag_imp = 1; fmin = batch_min_v; best_x = batch_best_x;
        hist_pos = [hist_pos; best_x]; hist_fmin = [hist_fmin; fmin]; %#ok<AGROW>
        hist_imp_mod(end+1,1) = best_mod; %#ok<AGROW>
        hist_imp_iter(end+1,1) = iter; %#ok<AGROW>
        stag_counter = 0;
    else
        stag_counter = stag_counter + 1;
    end

    if qn_imp, flag_imp = 1; stag_counter = 0; end   % quasi-Newton improved the best this generation

    % --- Memetic polish around the incumbent (never worsens best_x) ---
    do_local = (local_every > 0 && mod(iter, local_every) == 0) || (stag_counter >= 6 && mod(iter, 5) == 0);
    if pop_phase, do_local = do_local && evals - last_aux_evals >= 10 * (local_steps + 2); end
    if do_local
        ls = local_steps + 2 * (stag_counter >= 12);
        lp = local_probe_scale * (0.7 + 0.3 * (stag_counter < 12));
        [x_loc, f_loc, ev_loc] = memetic_polish(fcols, best_x, fmin, grad_signed, lb, ub, ls, lp);
        evals = evals + ev_loc;
        aux_cost = aux_cost + ev_loc;
        if f_loc < fmin
            aux_gain = aux_gain + gain_of(fmin - f_loc);
            flag_imp = 1;
            fmin = f_loc;
            best_x = x_loc;
            hist_pos = [hist_pos; best_x]; %#ok<AGROW>
            hist_fmin = [hist_fmin; fmin]; %#ok<AGROW>
            hist_imp_mod(end+1,1) = 0; %#ok<AGROW> % 0 marks a memetic-polish improvement
            hist_imp_iter(end+1,1) = iter; %#ok<AGROW>
            stag_counter = 0;
        end
    end

    grad_sq_acc = 0.95 * grad_sq_acc + 0.05 * (grad_signed.^2);
    lm_dirs = build_lm_dirs(hist_pos, min(10, max(3, round(sqrt(dim)))));

    % Keep the best point in every island archive (in the population phase
    % only in island 1: copies would take members away from the population)
    for k = 1:K_islands - (K_islands - 1) * pop_phase
        refsets{k}(1,:) = best_x; refset_vals{k}(1) = fmin;
    end

    % --- Micro-restart: refresh non-elite archive members ---
    restart_k = [];
    if T_stag_micro > 0 && ~pop_phase
        if use_families                % islands that stopped improving (REbo_v5: all, on a global stall)
            restart_k = find(island_quiet >= T_stag_micro)';
        elseif stag_counter > 0 && mod(stag_counter, T_stag_micro) == 0
            restart_k = 1:K_islands;
        end
    end
    if ~isempty(restart_k)
        for k = restart_k
            island_quiet(k) = 0;
            [~, sidx] = sort(refset_vals{k});
            n_keep = max(2, ceil(0.40 * size(refsets{k},1)));
            rep_idx = sidx(n_keep+1:end);
            if isempty(rep_idx), continue; end

            elite = refsets{k}(sidx(1:n_keep),:);
            n_rep = numel(rep_idx);
            sel = elite(randi(size(elite,1), n_rep, 1), :);
            jitter = randn(n_rep, dim) .* max(coord_sigma, 1e-4);
            cand_new = clip_bounds(0.75 * best_x + 0.25 * sel + 0.40 * jitter, lb, ub);

            refsets{k}(rep_idx,:) = cand_new;
            refset_vals{k}(rep_idx) = inf;
            ucb_rewards(k,:) = 0.5 * ucb_rewards(k,:);
        end
    end

    % --- Covariance update with Ledoit-Wolf shrinkage + negative direction ---
    if T_cov > 0 && mod(iter, T_cov) == 0 && iter > T_cov*2
        try
            all_ref = vertcat(refsets{:}); all_rv = vertcat(refset_vals{:});
            [~, srt] = sort(all_rv);
            mu_cov = min(20, floor(size(all_ref,1)/2));
            wc = log(mu_cov+1) - log(1:mu_cov); wc = wc/sum(wc);
            sel = all_ref(srt(1:mu_cov),:);
            dfs = sel - wc*sel;
            C_new = dfs'*diag(wc)*dfs;

            trace_c = max(1e-10, trace(C_new));
            alpha_lw = min(1.0, max(0.01, 1 - (mu_cov/dim)^2));
            C_new = (1-alpha_lw)*C_new + alpha_lw*(trace_c/dim)*eye(dim);

            c_lr = 0.15;
            C = (1-c_lr)*C + c_lr*C_new;
            C = (C+C')/2;
            [VC, DC] = eig(C); dc = max(diag(DC), 1e-10);
            C = VC*diag(dc)*VC';
            sqrt_C = VC*diag(sqrt(dc));
            has_cov = true;

            worst_n = min(10, floor(size(all_ref,1)*0.2));
            if worst_n > 2
                sel_w = all_ref(srt(end-worst_n+1:end),:);
                dfs_w = sel_w - mean(sel_w, 1);
                C_neg = (dfs_w'*dfs_w) / worst_n;
                [V_neg, D_neg] = eig((C_neg + C_neg')/2);
                [~, i_top] = max(diag(D_neg));
                C_neg_dir = V_neg(:, i_top)';
            end
        catch
            % keep the previous covariance
        end
    end

    % --- Island migration (ring topology) ---
    if T_mig > 0 && ~pop_phase && mod(iter, T_mig) == 0
        for k = 1:K_islands
            tgt = mod(k, K_islands) + 1;
            [~, wi] = max(refset_vals{tgt});
            if island_fmin(k) < refset_vals{tgt}(wi)
                refsets{tgt}(wi,:) = island_best_x(k,:);
                refset_vals{tgt}(wi) = island_fmin(k);
            end
        end
    end

    % --- Warm restart (LHS re-seeding of the archives) ---
    if stag_counter >= T_stag_max && ~pop_phase
        if disp_freq > 0
            fprintf('REvo: warm restart at generation %d (no improvement for %d generations)\n', ...
                iter, T_stag_max);
        end
        pop_nd = min(pop_maxn, ceil(pop_nd * 1.2));
        T_sa = T0_sa * 2;
        stag_counter = 0;
        for k = 1:K_islands
            n_k = size(refsets{k}, 1);                 % keeps a grown population's size
            if has_box
                new_pop = lb + lhs_design(n_k-1, dim) .* (ub - lb);
            else
                new_pop = sample_points(n_k-1, best_x, lb, ub, false, max(coord_sigma, 1e-4));
            end
            refsets{k} = [best_x; new_pop];
            refset_vals{k} = inf(n_k,1); refset_vals{k}(1) = fmin;
            ucb_counts(k,:) = ones(1,modules);
            ucb_rewards(k,:) = zeros(1,modules);
            lshade_MF(:) = 0.5 - 0.2 * shade_jso; lshade_MCR(:) = 0.5 + 0.3 * shade_jso;
            if shade_jso, lshade_MF(end) = 0.9; lshade_MCR(end) = 0.9; end
            shade_arch = zeros(0, dim);
            last_module(k) = evo_mods_active(randi(numel(evo_mods_active)));
            last_candidate(k,:) = best_x;
        end
    end

    trace_fmin(end+1,1) = fmin; %#ok<AGROW>
    all_v = vertcat(refset_vals{:});
    trace_pmed(end+1,1) = median(all_v(isfinite(all_v))); %#ok<AGROW>
    trace_evals(end+1,1) = evals; %#ok<AGROW>

    if ~isempty(opts.checkpoint_file) && mod(iter, max(1, opts.checkpoint_every)) == 0
        info = wrap_info(collect_info());   % the whole run's info
        save(opts.checkpoint_file, 'info');
    end

    % --- Display ---
    if disp_freq > 0 && (mod(iter, disp_freq) == 0 || iter < 3)
        rel_imp = 0;
        if numel(hist_fmin) > 1, rel_imp = 1 - fmin/hist_fmin(end-1); end
        [~, best_isl] = min(island_fmin);
        [~, top_f] = max(fam_P);
        fam_txt = family_names{top_f};
        fprintf('T:%6.1f|It:%5d|Pop:%4d|Fam:%-13s|Isl:%d|Ev:%8d|Fmin:%.6e|BstIsl:%2d|Mod:%2d|Div:%2d|Grd:%.1e|SA:%.1e|Stg:%d\n', ...
            toc(t_start), it0 + iter, pop_core, fam_txt, K_islands, ev0 + evals, fmin, best_isl, best_mod, ...
            numel(unique(gen_by)), rel_imp, T_sa, stag_counter);
    end
end

% ======================= 7. OUTPUT =======================================
info = collect_info();
best_x = best_x(:);

    function [g, ev] = gradient_at(x)
        % Gradient at the row vector x from the configured source.
        switch grad_mode
            case 'spsa'
                [g, ev] = spsa_gradient(fcols, x, lb, ub);
            case 'fd'
                g = fd_gradient_bounded(fcols, x, opts.fd_step, lb, ub);
                ev = 2*dim;
            otherwise
                g = grad_fun(x', varargin{:});
                ev = grad_cost;
        end
    end

    function c = gain_of(df)
        % Credit of an improvement df of the point a trial competes with: 1
        % in the core archives (an improvement of the best: 1 + 5); in the
        % population phase 1, or with credit_size df in units of the
        % population's spread (median minus best), at most 1.
        if ~pop_phase
            c = 6;
        elseif credit_size
            c = min(1, df / pop_spread);
        else
            c = 1;
        end
    end

    function r = family_rates()
        % Success rate per family over its window, shrunk towards the pooled
        % rate of all families (2 pseudo-trials).
        lo_all = max(1, iter - fam_win + 1);
        pooled = sum(fam_hist_s(lo_all:end, :), 'all') / max(1, sum(fam_hist_n(lo_all:end, :), 'all'));
        r = zeros(1, n_fam);
        for ff = 1:n_fam
            lo = max(fam_from(ff), iter - fam_win + 1);
            r(ff) = (sum(fam_hist_s(lo:end, ff)) + 2 * pooled) / (sum(fam_hist_n(lo:end, ff)) + 2);
        end
        r = max(r, 1e-6);
    end

    function out = collect_info()
        % Snapshot of the run; also the warm-start input (options.info).
        out = struct();
        out.best_x = best_x(:);
        out.fmin = fmin;
        out.evals = evals;
        out.iter = iter;
        out.time = toc(t_start);
        out.stop_reason = stop_reason;
        out.trace_fmin = trace_fmin;
        out.trace_evals = trace_evals;
        out.hist_fmin = hist_fmin;
        out.hist_pos = hist_pos;
        out.hist_best_mod = hist_best_mod;
        out.hist_best_mod_iter = hist_best_mod_iter;
        out.hist_imp_mod = hist_imp_mod;
        out.hist_imp_iter = hist_imp_iter;
        out.refset = vertcat(refsets{:});
        out.refset_vals = vertcat(refset_vals{:});
        out.refset_island = repelem((1:K_islands)', cellfun(@(r) size(r,1), refsets));
        out.C = C;
        out.coord_sigma = coord_sigma;
        out.ucb_rewards = ucb_rewards;
        out.ucb_counts = ucb_counts;
        out.lshade_MF = lshade_MF;
        out.lshade_MCR = lshade_MCR;
        out.lm_dirs = lm_dirs;
        out.pop_phase_start = pop_start;        % generation the population phase began (NaN: never)
        out.soft_resets = soft_resets;          % generations of the stall-triggered soft resets
        out.family_changes = fam_changes;       % [generation, family] where a family's rate changed
        out.family_credit = fam_hist_s;         % successes credited per generation and family
        out.family_trials = fam_hist_n;         % trials per generation and family
        out.module_trials = mod_trials;         % trials per module
        out.module_credit = mod_credit;         % credited successes per module
        out.module_names = module_names;
        out.family_names = family_names;
        out.family_share = fam_trace;
        out.options = rmfield(opts, 'info');
    end
end

function o = phase_options(opts)
% Options of the population phase: the user's options it shares with the
% member phase, phase_np and phase_ramp, and the island engine's own
% settings (fixed, as in REvo 5k). The caller sets the remaining budget.
shared = {'maxevals', 'maxiter', 'max_time', 'target_f', 'display', 'checkpoint_file', ...
    'checkpoint_every', 'vectorized', 'parallel', 'fail_value', 'grad_refresh', 'grad_cost', ...
    'grad_clip', 'fd_step', 'quasi_newton', 'refset_size', 'modules', 'custom_modules', ...
    'T_cov', 'T_sens', 'surrogate_lcb_kappa', 'max_eval_archive', 'softcap_obj', ...
    'penalty_threshold', 'sres_pf', 'stall_window', 'stall_tol', 'shade_variant', ...
    'local_every', 'local_steps', 'local_probe_scale', 'continuity_alpha', 'mutation_floor'};
o = struct();
for k = 1:numel(shared), o.(shared{k}) = opts.(shared{k}); end
o.seed = [];                % the rng stream goes on
o.info = [];
o.offset = [0 0];           % the member phase's generations and evaluations (display)
o.pop_np = opts.phase_np;
o.pop_ramp = opts.phase_ramp;
o.pop_init = 150;           % (the island engine's generation size; sets the phase's
o.pop_min = 80;             %  budget estimate when maxiter limits the run)
o.pop_size = 300;
o.K_islands = 10;           % islands the phase population is split over
o.T_mig = 20;               % (migration, surrogate, restarts and module smoothing
o.use_surrogate = 1;        %  pause in the population phase)
o.surrogate_warmup = 40;
o.T_stag = 180;             % stagnant generations that count as hard stagnation: 8% of it
o.T_stag_micro = 20;
o.smooth_modules = 0;
o.module_inertia = 0.08;
o.adaptive_continuity = 1;
o.continuity_off_stag = 10;
o.cont_step_floor = 5e-3;
o.c_ucb = 0.5;
o.module_families = true;
o.family_pmin = 0.02;       % smallest share of the trials a family keeps
o.family_window = 50;       % generations a family's success rate looks back
o.credit_size = true;       % credit = improvement in units of the population's spread
o.sa_cooling = 0.12;
o.sa_delta_frac = 0.003;
o.grad_tol = 1e-7;
o.improve_tol = 1e-8;
o.hard_stag_explore = 0.25;
end

function info = merge_phase(info, i5)
% The whole run's info: the member phase's info at the handoff with the
% population phase's results appended (and its own info as phase_info).
it0 = info.iter; ev0 = info.evals; f0 = info.fmin;
info.handoff_iter = it0;                % generations and evaluations of the member phase
info.handoff_evals = ev0;
info.pop_phase_start = it0 + 1;         % generation the population phase began (NaN: never)
info.phase_info = i5;
if i5.fmin < f0, info.best_x = i5.best_x(:); info.fmin = i5.fmin; end
info.evals = ev0 + i5.evals;
info.iter = it0 + i5.iter;
info.time = info.time + i5.time;
info.stop_reason = i5.stop_reason;
info.trace_fmin = [info.trace_fmin(:); min(i5.trace_fmin(:), f0)];
info.trace_evals = [info.trace_evals(:); ev0 + i5.trace_evals(:)];
info.hist_fmin = [info.hist_fmin(:); i5.hist_fmin(:)];
info.hist_pos = [info.hist_pos; i5.hist_pos];
info.hist_best_mod = [info.hist_best_mod(:); i5.hist_best_mod(:)];
info.hist_best_mod_iter = [info.hist_best_mod_iter(:); it0 + i5.hist_best_mod_iter(:)];
info.hist_imp_mod = [info.hist_imp_mod(:); i5.hist_imp_mod(:)];
info.hist_imp_iter = [info.hist_imp_iter(:); it0 + i5.hist_imp_iter(:)];
info.module_trials = info.module_trials + i5.module_trials;
info.module_credit = info.module_credit + i5.module_credit;
end

% =========================================================================
% MODULE DISPATCH - BUILT-IN MODULES 3..80 AND CUSTOM MODULES 81+
% =========================================================================
function [y, F_used, CR_used, parent] = execute_module(id, best_x, refset, grad, dim, p)
% parent: refset row the candidate competes with one-to-one (module 51; the DE
% modules 21, 22, 32 and 44 in the population phase), else NaN
y = best_x;
F_used = NaN;
CR_used = NaN;
parent = NaN;
dim_refset = size(refset,1);
if any(id == [21 22 32 44]) && isfield(p, 'parent_slot') && isfield(p, 'de_MF')
    parent = min(p.parent_slot, dim_refset);
    [y, F_used, CR_used] = de_phase_trial(id, refset(parent,:), p, dim);
    return
end
switch id
    % =================== CORE MODULES 3-29 ===============================
    case 3 % GEV signal perturbation
        signal = -0.5+rand(1,dim); signal = signal./max(abs(signal),1e-10);
        y = y + gev_rand(0.2,0.5,[1,dim]).*p.ppr_mean.*signal;
    case 4 % Inverse-gamma range burst
        tr = refset(randi(dim_refset),:);
        Mu = (rand<0.5)*best_x + (rand>=0.5)*tr;
        ll = Mu-p.pulsemax; ul = Mu+p.pulsemax;
        ginv = rand(1,dim)*2; r = rand(1,dim).*ginv.*((ul-ll)/2);
        y = Mu + r.*randn(1,dim);
    case 5 % Refset crossover
        y = crossover(refset(randi(dim_refset),:), best_x);
    case 6 % Sparse relative mutation (Mutate R1)
        y = mutate_r1(y, p.mean_pmf, p.ppr_mean, p.mutation_floor);
    case 7 % Best crossover recombination
        y = refset(randi(dim_refset),:);
        pc = max(0.1,1-p.mean_pmf);
        nc = randperm(dim, ceil(pc*dim));
        y(nc) = crossover(y(nc),best_x(nc));
    case 8 % Sub-pool revert
        y = mutate_r1(y,p.mean_pmf,p.ppr_mean*2, p.mutation_floor);
        pos = rand(1,dim)<0.5;
        if rand<0.5, y(pos) = best_x(pos);
        else, tr = refset(randi(dim_refset),:); y(pos) = tr(pos); end
    case 9 % History gradient jump
        py = y-p.hist_last; vs = abs(py); vs(vs==0) = p.pulsemin;
        up = abs(0.01./min(vs)); if up>1e4, up = p.pulsemin+rand*1e4; end
        y = y + up.*py.*(0.96+0.04*rand(1,dim));
    case 10 % Trajectory tracking / momentum
        sp = y-p.hist_last;
        sp_val = sum(sp.^2)/max(vecnorm(p.hist_last),1e-8);
        m_speed = max(mean(p.speed),1e-15);
        if sp_val/dim > 5*m_speed/dim
            y = p.hist_last+(y-p.hist_last).*(m_speed*(1+abs(randn)))./max(sp_val,1e-10).*rand(1,dim);
        elseif sp_val==0
            sp_val = sqrt(5*m_speed/dim*rand*dim/max(vecnorm(p.hist_last),1e-8));
            y = mutate_r1(y,p.mean_pmf,sp_val./max(1,ceil(p.mean_pmf*dim)).*ones(1,dim), p.mutation_floor);
        end
    case 11 % Multi-focal local Gaussian probe
        tr = refset(randi(dim_refset),:);
        if rand<0.5, tr = best_x; end
        y = tr + randn(1,dim).*max(p.pulsemin, 0.25*p.ppr_mean);
    case 12 % Batch-best exploitation
        y = p.besttemp + p.pulsemin*randn(1,dim).*max(abs(p.besttemp),1e-8);
    case 13 % PSO-like step
        tr = refset(randi(dim_refset),:);
        y = y+0.05*(-1+2*gev_rand(0.2,0.5,[1,dim]));
        v_pso = rand(1,dim).*(y-tr);
        y = y+rand*0.729*v_pso+max(p.ppr_mean)*2.025*(tr-y)+max(p.ppr_mean)*2.025*(best_x-y);
    case 14 % Balanced crossover-mutation bridge
        tr = refset(randi(dim_refset),:);
        y = crossover(tr,best_x);
        y = mutate_r1(y,p.mean_pmf,max(p.pulsemin,0.5*p.ppr_mean), p.mutation_floor);
    case 15 % Important-variable reversion
        y = mutate_r1(y,p.mean_pmf,p.ppr_mean*2, p.mutation_floor);
        imp_idx = find(p.gradjc>mean(p.gradjc));
        if ~isempty(imp_idx)
            ti = pick_subset(imp_idx,ceil((0.33+rand*0.67)*numel(imp_idx)));
            y(ti) = best_x(ti);
        end
    case 16 % Markov-chain directional move
        dX_rel = diff(p.hist_pos); states_hist = sign(dX_rel); magnitudes = abs(dX_rel);
        next_state = zeros(1,dim); mag_pred = zeros(1,dim);
        for d = 1:dim
            if isempty(states_hist) || size(states_hist,1)<2
                next_state(d) = sign(randn); mag_pred(d) = p.pulsemax*rand; continue;
            end
            prev_s = states_hist(end,d);
            idx_h = find(states_hist(1:end-1,d)==prev_s);
            if isempty(idx_h), next_state(d) = prev_s;
            else, nc = states_hist(idx_h+1,d); next_state(d) = nc(randi(length(nc))); end
            mags = magnitudes(magnitudes(:,d)>0,d);
            if numel(mags)>3
                mu_l = mean(log(max(mags,1e-12))); sig_l = max(std(log(max(mags,1e-12))),1e-4);
                comp = exp(mu_l+sig_l*randn);
                mag_pred(d) = max(min(comp,p.pulsemax),p.pulsemin);
            else, mag_pred(d) = p.pulsemax*rand; end
        end
        y = best_x + next_state.*mag_pred;
    case 17 % Empirical pseudo-inverse projection
        K = min(dim*2,size(p.hist_pos,1)-1);
        if K>1
            HX = p.hist_pos(end-K:end,:); HF = p.hist_fmin(end-K:end);
            dX = HX-HX(end,:); dF = HF-HF(end);
            try
                lambda_r = max(1e-6, 1e-3 * trace(dX'*dX) / dim);
                W = (dX'*dX+lambda_r*eye(dim))\(dX'*dF);
                tdF = -abs(HF(end))*0.05-1e-6;
                if sum(W.^2)>1e-12
                    dx = tdF*W'/(W'*W+1e-8);
                    y = p.hist_pos(end,:)+dx*rand;
                end
            catch, y = y+p.pulsemin*randn(1,dim).*y; end
        else, y = y+p.pulsemin*randn(1,dim).*y; end
    case 18 % ADAM gradient step
        lr = max(mean(p.speed),5e-3);
        ns = sqrt(lr)*1e-3*max(abs(grad)); gn = grad+ns.*randn(1,dim);
        ma = 0.9*p.m_adam+0.1*gn; va = 0.999*p.v_adam+0.001*(gn.^2);
        as = lr.*ma./(sqrt(va)+1e-8);
        y = best_x-as.*(0.5+rand(1,dim));
    case 19 % Global PSO step
        c1 = 1.496; c2 = 1.496; w_n = 0.729;
        tr = refset(randi(dim_refset),:);
        cog = c1.*rand(1,dim).*(tr-best_x); soc = c2.*rand(1,dim).*(p.besttemp-best_x);
        mut = p.pulsemin*randn(1,dim);
        if size(p.hist_pos,1)>1, gv = best_x-p.hist_pos(end-1,:);
        else, gv = zeros(1,dim); end
        y = best_x+w_n*gv+cog+soc+mut;
    case 20 % Chained crossover + mutation
        tr = refset(randi(dim_refset),:);
        y = crossover(tr,best_x);
        y = mutate_r1(y,p.mean_pmf,p.ppr_mean, p.mutation_floor);
    case 21 % DE rand/1/bin
        pool = [refset;best_x;p.besttemp;p.hist_last];
        i3 = randperm(size(pool,1),3);
        F = 0.4+0.5*rand; CR = 0.6+0.35*rand;
        mutant = pool(i3(1),:)+F.*(pool(i3(2),:)-pool(i3(3),:));
        target = refset(randi(dim_refset),:);
        mask = rand(1,dim)<CR; mask(randi(dim)) = true;
        y = target; y(mask) = mutant(mask);
    case 22 % DE current-to-best/1
        xc = refset(randi(dim_refset),:);
        pool = [refset;best_x;p.besttemp;p.hist_last];
        i2 = randperm(size(pool,1),2);
        F = 0.4+0.5*rand; CR = 0.6+0.35*rand;
        mutant = xc+F.*(best_x-xc)+F.*(pool(i2(1),:)-pool(i2(2),:));
        mask = rand(1,dim)<CR; mask(randi(dim)) = true;
        y = xc; y(mask) = mutant(mask);
    case 23 % Subspace PCA pseudo-inverse
        K = min(dim*2,size(p.hist_pos,1)-1);
        if K>3
            HX = p.hist_pos(end-K:end,:); HF = p.hist_fmin(end-K:end);
            dX = HX-HX(end,:); dF = HF-HF(end);
            try
                [~,S,V] = svd(dX,'econ'); sv = diag(S);
                en = cumsum(sv.^2)/sum(sv.^2); ki = find(en>0.95,1);
                if isempty(ki), ki = 1; end
                Vs = V(:,1:ki); dXs = dX*Vs;
                lambda_r = max(1e-6, 1e-3 * trace(dXs'*dXs) / ki);
                Ws = (dXs'*dXs+lambda_r*eye(ki))\(dXs'*dF);
                tdF = -max(abs(HF(end))*0.05,1e-6);
                if sum(Ws.^2)>1e-12
                    dx = (tdF*Ws'/(Ws'*Ws+1e-8))*Vs';
                    y = p.hist_pos(end,:)+dx*rand;
                end
            catch
                y = y+p.pulsemin*randn(1,dim).*y;
            end
        else
            y = y+p.pulsemin*randn(1,dim).*y;
        end
    case 24 % LOESS-weighted pseudo-inverse
        K = min(dim*2,size(p.hist_pos,1)-1);
        if K>1
            HX = p.hist_pos(end-K:end,:); HF = p.hist_fmin(end-K:end);
            dX = HX-HX(end,:); dF = HF-HF(end);
            try
                WO = diag(exp(-(K:-1:0)'*0.2));
                dXw = WO*dX; dFw = WO*dF;
                lambda_r = max(1e-6, 1e-3 * trace(dXw'*dXw) / dim);
                Wa = (dXw'*dXw+lambda_r*eye(dim))\(dXw'*dFw);
                tdF = -max(abs(HF(end))*0.05,1e-6);
                if sum(Wa.^2)>1e-12
                    dx = tdF*Wa'/(Wa'*Wa+1e-8);
                    y = p.hist_pos(end,:)+dx*rand;
                end
            catch
                y = y+p.pulsemin*randn(1,dim).*y;
            end
        else
            y = y+p.pulsemin*randn(1,dim).*y;
        end
    case 25 % Sparse L0 pseudo-gradient
        K = min(dim*2,size(p.hist_pos,1)-1);
        if K>1
            HX = p.hist_pos(end-K:end,:); HF = p.hist_fmin(end-K:end);
            dX = HX-HX(end,:); dF = HF-HF(end);
            try
                lambda_r = max(1e-6, 1e-3 * trace(dX'*dX) / dim);
                W = (dX'*dX+lambda_r*eye(dim))\(dX'*dF);
                Ws = W; Ws(abs(W) <= median(abs(W))) = 0;
                tdF = -max(abs(HF(end))*0.05,1e-6);
                if sum(Ws.^2)>1e-12
                    dx = tdF*Ws'/(Ws'*Ws+1e-8);
                    y = p.hist_pos(end,:)+dx*rand;
                end
            catch
                y = y+p.pulsemin*randn(1,dim).*y;
            end
        else
            y = y+p.pulsemin*randn(1,dim).*y;
        end
    case 26 % Orthogonal null-space exploration
        K = min(dim*2,size(p.hist_pos,1)-1);
        if K>3
            dX = p.hist_pos(end-K:end,:)-p.hist_pos(end,:);
            try
                [~,~,V] = svd(dX,'econ');
                nn = max(1,floor(size(V,2)*0.10)); Vn = V(:,end-nn+1:end);
                mut = (randn(1,dim).*p.pulsemax).*(rand(1,dim)<p.mean_pmf);
                y = best_x+mut*(Vn*Vn');
            catch
                y = y+p.pulsemax*randn(1,dim).*y;
            end
        else
            y = y+p.pulsemax*randn(1,dim).*y;
        end
    case 27 % Subspace quasi-Newton
        K = min(dim*2,size(p.hist_pos,1)-1);
        if K>25
            HX = p.hist_pos(end-K:end,:); HF = p.hist_fmin(end-K:end);
            dX = HX-HX(end,:); dF = HF-HF(end);
            try
                [~,~,V] = svd(dX,'econ'); sd = min(10,size(V,2)); Vs = V(:,1:sd);
                dXs = dX*Vs;
                Z = [ones(K+1,1),dXs,0.5*dXs.^2];
                lambda_r = max(1e-6, 1e-3 * trace(Z'*Z) / size(Z,2));
                coef = (Z'*Z+lambda_r*eye(size(Z,2)))\(Z'*dF);
                gs = coef(2:sd+1)'; hs = max(coef(sd+2:end)',1e-4);
                y = p.hist_pos(end,:)+((-gs./hs)*Vs')*rand;
            catch
                y = y+p.pulsemin*randn(1,dim).*y;
            end
        else
            y = y+p.pulsemin*randn(1,dim).*y;
        end
    case 28 % Local Shepard surrogate
        K = min(dim*2,size(p.hist_pos,1)-1);
        if K>10
            dX = p.hist_pos(end-K:end,:)-p.hist_pos(end,:);
            try
                [sd,idx] = sort(sum(dX.^2,2));
                nn = min(10,length(idx));
                w = 1./(sd(1:nn)+1e-8); w = w/sum(w);
                y = best_x-(w'*dX(idx(1:nn),:))*(0.5+rand);
            catch
                y = y+p.pulsemin*randn(1,dim).*y;
            end
        else
            y = y+p.pulsemin*randn(1,dim).*y;
        end
    case 29 % Spline momentum
        Kk = 8;
        if size(p.hist_pos,1)>Kk
            HX = p.hist_pos(end-Kk:end,:); t = (-Kk:0)';
            A = [ones(Kk+1,1),t,t.^2];
            try
                coef = (A'*A+1e-6*eye(3))\(A'*HX);
                y = best_x+([1,1,1]*coef-best_x)*rand;
            catch
                y = y+p.pulsemin*randn(1,dim).*y;
            end
        else
            y = y+p.pulsemin*randn(1,dim).*y;
        end

    % =================== EXTENDED MODULES 30-55 ==========================
    case 30 % Levy flight, scaled by the inverse Fisher diagonal
        L = levy_rand(dim, 1.5);
        inv_hess_proxy = 1 ./ (p.grad_sq_acc + 1e-8);
        fim_scale = min(10, inv_hess_proxy / mean(inv_hess_proxy));
        mask = zeros(1,dim); mask(p.sensitive_dims) = 1;
        y = best_x + p.ppr_mean .* (0.5*mask + 0.1*(1-mask)) .* fim_scale .* L;
    case 31 % Correlated Gaussian via learned covariance
        if p.has_cov
            y = best_x + max(mean(p.ppr_mean), 1e-4) * (randn(1,dim) * p.sqrt_C');
        else
            y = best_x + p.ppr_mean .* randn(1,dim);
        end
    case 32 % Composite DE (CoDE)
        pool = [refset; best_x; p.besttemp; p.hist_last];
        switch randi(3)
            case 1 % rand/1/bin, F=0.4, CR=0.9
                i3 = randperm(size(pool,1),3);
                mutant = pool(i3(1),:)+0.4*(pool(i3(2),:)-pool(i3(3),:));
                CR = 0.9;
            case 2 % rand/2/bin, F=0.8, CR=0.2
                i5 = randperm(size(pool,1),min(5,size(pool,1)));
                if numel(i5)>=5
                    mutant = pool(i5(1),:)+0.8*(pool(i5(2),:)-pool(i5(3),:))+0.8*(pool(i5(4),:)-pool(i5(5),:));
                else
                    mutant = pool(i5(1),:)+0.8*(pool(i5(2),:)-pool(i5(min(3,end)),:));
                end
                CR = 0.2;
            otherwise % current-to-best/1, F=0.5, CR=0.5
                xc = refset(randi(dim_refset),:);
                i2 = randperm(size(pool,1),2);
                mutant = xc+0.5*(best_x-xc)+0.5*(pool(i2(1),:)-pool(i2(2),:));
                CR = 0.5;
        end
        mask = rand(1,dim)<CR; mask(randi(dim)) = true;
        y = refset(randi(dim_refset),:); y(mask) = mutant(mask);
    case 33 % Opposition-based learning
        if p.has_box
            if rand < 0.5
                y = p.lb + p.ub - best_x;
            else
                center = (p.lb + p.ub)/2;
                y = center + rand(1,dim).*(p.lb + p.ub - best_x - center);
            end
        else
            y = best_x + p.pulsemax * randn(1,dim);
        end
    case 34 % Multi-step ADAM walk (4-6 steps)
        lr = max(mean(p.speed),5e-3);
        y_walk = best_x; m_w = p.m_adam; v_w = p.v_adam;
        for s = 1:(3 + randi(3))
            gn = grad + sqrt(lr)*1e-3*max(abs(grad)).*randn(1,dim);
            m_w = 0.9*m_w + 0.1*gn;
            v_w = 0.999*v_w + 0.001*(gn.^2);
            y_walk = y_walk - (lr.*m_w./(sqrt(v_w)+1e-8)).*(0.8+0.4*rand(1,dim));
            y_walk = clip_bounds(y_walk, p.lb, p.ub);
        end
        y = y_walk;
    case 35 % Trust-region quadratic step
        K = min(dim*2, size(p.hist_pos,1)-1);
        if K > 5
            HX = p.hist_pos(end-K:end,:); HF = p.hist_fmin(end-K:end);
            dX = HX-HX(end,:); dF = HF-HF(end);
            try
                [~,~,V] = svd(dX,'econ');
                sd = min(8,size(V,2)); Vs = V(:,1:sd); dXs = dX*Vs;
                Z = [ones(K+1,1),dXs,0.5*dXs.^2];
                lambda_r = max(1e-6, 1e-3 * trace(Z'*Z) / size(Z,2));
                coef = (Z'*Z+lambda_r*eye(size(Z,2)))\(Z'*dF);
                gs = coef(2:sd+1)'; hs = max(coef(sd+2:end)',1e-4);
                Delta = max(p.ppr_mean)*2;
                dx_sub = -gs./hs;
                if norm(dx_sub) > Delta, dx_sub = dx_sub * (Delta/norm(dx_sub)); end
                y = p.hist_pos(end,:) + (dx_sub * Vs') * (0.5+0.5*rand);
            catch, y = y + p.pulsemin*randn(1,dim); end
        else, y = y + p.pulsemin*randn(1,dim); end
    case 36 % Nelder-Mead reflection of the archive simplex
        [~,si] = sort(p.refset_vals_k);
        simplex = refset(si(1:min(5,dim_refset)),:);
        centroid = mean(simplex(1:end-1,:),1);
        y = centroid + (1 + rand)*(centroid - simplex(end,:));
    case 37 % Multi-parent ensemble crossover
        k_par = min(5,dim_refset);
        [~,si] = sort(p.refset_vals_k);
        w_r = 1./(1:k_par)'; w_r = w_r/sum(w_r);
        y = w_r' * refset(si(1:k_par),:) + 0.5*p.ppr_mean.*randn(1,dim);
    case 38 % Coordinate-wise adaptive mutation
        boost = ones(1,dim);
        boost(p.sensitive_dims) = 1 + rand*2;
        y = best_x + p.coord_sigma .* randn(1,dim) .* boost;
    case 39 % Stochastic tunneling between archive members
        i1 = randi(dim_refset); i2 = randi(dim_refset);
        while i2==i1 && dim_refset>1, i2 = randi(dim_refset); end
        al = 0.3+0.6*rand;
        if p.refset_vals_k(i1) < p.refset_vals_k(i2), y = al*refset(i1,:)+(1-al)*refset(i2,:);
        else, y = al*refset(i2,:)+(1-al)*refset(i1,:); end
        y = y + 0.1*p.ppr_mean.*tan(pi*(rand(1,dim)-0.5));
    case 40 % Latin hypercube refinement
        Delta_lhs = max(p.ppr_mean, p.coord_sigma) * 2;
        y = best_x + (lhs_design(1, dim) - 0.5) .* Delta_lhs * 2;
    case 41 % Gradient-informed crossover
        tr = refset(randi(dim_refset),:);
        y = tr;
        sens_mask = false(1,dim); sens_mask(p.sensitive_dims) = true;
        y(sens_mask) = best_x(sens_mask);
        blend = rand(1,dim);
        y(~sens_mask) = blend(~sens_mask).*tr(~sens_mask) + (1-blend(~sens_mask)).*best_x(~sens_mask);
        y = y + p.pulsemin*randn(1,dim).*max(abs(y),1e-8);
    case 42 % Kernel regression local model
        K = min(dim*2,size(p.hist_pos,1)-1);
        if K>10
            dX = p.hist_pos(end-K:end,:)-p.hist_pos(end,:);
            try
                [sd,idx] = sort(sum(dX.^2,2)); nn = min(20,length(idx));
                w = exp(-sd(1:nn)/(2*max(sd(nn),1e-8))); w = w/sum(w);
                y = best_x - (w'*dX(idx(1:nn),:))*(0.5+rand) + sqrt(sd(2)+1e-8)*randn(1,dim)*0.1;
            catch
                y = y+p.pulsemin*randn(1,dim);
            end
        else
            y = y+p.pulsemin*randn(1,dim);
        end
    case 43 % Block coordinate descent
        block_size = min(20,dim);
        bd = sort(randperm(dim, block_size));
        lr_b = max(mean(p.speed),5e-3);
        gb = grad(bd);
        for s = 1:3
            gn = gb + sqrt(lr_b)*1e-3*max(abs(gb)).*randn(1,block_size);
            y(bd) = y(bd) - lr_b*gn.*(0.5+rand(1,block_size));
        end
    case 44 % Covariance-adapted DE
        pool = [refset;best_x;p.besttemp;p.hist_last];
        i3 = randperm(size(pool,1),3);
        diff_vec = pool(i3(2),:)-pool(i3(3),:);
        F = 0.4+0.5*rand;
        if p.has_cov, diff_vec = (p.sqrt_C * diff_vec')'; end
        mutant = pool(i3(1),:) + F * diff_vec;
        CR = 0.6+0.35*rand;
        mask = rand(1,dim)<CR; mask(randi(dim)) = true;
        y = refset(randi(dim_refset),:); y(mask) = mutant(mask);
        F_used = F; CR_used = CR;
    case 45 % Negative-CMA repulsion
        z = randn(1,dim);
        if p.has_cov, step_pos = z * p.sqrt_C';
        else, step_pos = z .* p.ppr_mean; end
        if ~isempty(p.C_neg_dir)
            step_pos = step_pos - 0.5 * (step_pos * p.C_neg_dir') * p.C_neg_dir;
        end
        y = best_x + max(mean(p.ppr_mean), 1e-4) * step_pos;
    case 46 % LM-CMA limited-memory directional sampling
        if ~isempty(p.lm_dirs)
            step = randn(1, size(p.lm_dirs,1)) * p.lm_dirs;
            step = step ./ max(norm(step), 1e-10);
            y = best_x + max(mean(max(p.coord_sigma, p.ppr_mean)), 1e-4) * step;
        else
            y = best_x + p.ppr_mean .* randn(1,dim);
        end
    case 47 % xNES-like natural-gradient step
        z = randn(1,dim);
        if p.has_cov, z = z * p.sqrt_C'; end
        y = best_x + max(mean(p.ppr_mean), 1e-4) * (z - (0.15 + 0.10*rand) * p.nat_dir);
    case 48 % eSS-style path relinking between elites
        [~,si] = sort(p.refset_vals_k);
        k_el = min(4, dim_refset);
        elites = refset(si(1:k_el),:);
        lambda = rand;
        y_path = (1-lambda)*elites(1,:) + lambda*elites(min(2,k_el),:);
        if k_el >= 3
            w = rand(1,k_el); y_mix = (w / max(sum(w),1e-12)) * elites;
        else
            y_mix = y_path;
        end
        y = 0.6*y_path + 0.4*y_mix + 0.2*p.coord_sigma.*randn(1,dim);
    case 49 % VNS neighbourhood switching
        radii = [0.25, 0.50, 1.00, 1.50];
        lv = radii(randi(numel(radii)));
        idx = randperm(dim, min(dim, max(2, ceil((0.1 + 0.4*rand) * dim))));
        y(idx) = y(idx) + lv * p.coord_sigma(idx) .* randn(1,numel(idx));
    case 50 % SRES-style feasible/infeasible blending
        [~,si] = sort(p.refset_vals_k);
        n_feas = min(dim_refset, max(2, ceil(0.4 * dim_refset)));
        rho = 0.35 + 0.55 * rand;
        y = rho * refset(si(randi(n_feas)),:) + (1-rho) * refset(si(randi([n_feas, dim_refset])),:);
        y = y + 0.15 * max(p.pulsemin, p.ppr_mean) .* randn(1,dim);
    case 51 % L-SHADE / jSO current-to-pbest(-w)/1/bin with archive
        % (Tanabe & Fukunaga 2014; jSO: Brest, Maucec & Boskovic 2017)
        % The parent is a refset row; the trial replaces it only if it is
        % not worse. Donors come from all islands' refsets (pbest: the top p)
        % and from the archive of replaced parents. jSO bounds F and CR early
        % in the run and weights the pbest step by the run's progress
        % (p.shade_frac: share of the budget used in the population phase).
        parent = randi(dim_refset);
        if isfield(p, 'parent_slot') && p.parent_slot <= dim_refset, parent = p.parent_slot; end
        xc = refset(parent,:);
        r = randi(numel(p.lshade_MF_k));
        if p.lshade_MCR_k(r) < 0
            CR_used = 0;
        else
            CR_used = min(max(p.lshade_MCR_k(r) + 0.1*randn, 0), 1);
        end
        F_used = 0;
        while F_used <= 0
            F_used = p.lshade_MF_k(r) + 0.1*tan(pi*(rand - 0.5));
        end
        F_used = min(F_used, 1);
        Fw = F_used;
        if p.shade_jso
            fr = p.shade_frac;
            if fr < 0.25, CR_used = max(CR_used, 0.7); elseif fr < 0.5, CR_used = max(CR_used, 0.6); end
            if fr < 0.6, F_used = min(F_used, 0.7); end
            Fw = F_used * (0.7 * (fr < 0.2) + 0.8 * (fr >= 0.2 && fr < 0.4) + 1.2 * (fr >= 0.4));
        end
        x_pb = p.pool_best(randi(size(p.pool_best,1)),:);
        x_r1 = p.pool_X(randi(size(p.pool_X,1)),:);
        ext = [p.pool_X; p.shade_arch_k];
        x_r2 = ext(randi(size(ext,1)),:);
        v = xc + Fw*(x_pb - xc) + F_used*(x_r1 - x_r2);
        if ~isempty(p.lb), lo = v < p.lb; v(lo) = (p.lb(lo) + xc(lo)) / 2; end   % halfway to the bound
        if ~isempty(p.ub), hi = v > p.ub; v(hi) = (p.ub(hi) + xc(hi)) / 2; end
        mask = rand(1,dim) < CR_used; mask(randi(dim)) = true;
        y = xc; y(mask) = v(mask);
    case 52 % AMALGAM-style multimethod fusion (DE + CMA + gradient)
        pool = [refset;best_x;p.besttemp;p.hist_last];
        i3 = randperm(size(pool,1),3);
        cA = pool(i3(1),:) + 0.6*(pool(i3(2),:)-pool(i3(3),:));
        z = randn(1,dim);
        if p.has_cov, cB = best_x + max(mean(p.ppr_mean),1e-4) * (z*p.sqrt_C');
        else, cB = best_x + p.ppr_mean.*z; end
        cC = best_x - 0.05 * grad .* (0.5 + rand(1,dim));
        w = max(0.01, [0.40, 0.35, 0.25] + 0.10*randn(1,3)); w = w / sum(w);
        y = w(1)*cA + w(2)*cB + w(3)*cC;
    case 53 % Memetic deterministic micro-polish proposal
        gdir = grad;
        if norm(gdir) < 1e-12, gdir = randn(1,dim); end
        gdir = gdir ./ max(norm(gdir), 1e-12);
        step = max(p.coord_sigma, 0.2 * p.ppr_mean);
        for s = 1:3
            y = 0.5 * y + 0.5 * (y - 0.5^(s-1) * step .* gdir);
        end
    case 54 % BO-style surrogate lower-confidence-bound candidate
        if size(p.archive_X,1) > 30
            cand = best_x + randn(24,dim) .* max(p.coord_sigma, p.ppr_mean);
            [mu_hat, sig_hat] = rbf_predict_uncertainty(cand, p.archive_X, p.archive_F, 20);
            [~, bi] = min(mu_hat - p.surrogate_lcb_kappa * sig_hat);
            y = cand(bi,:);
        else
            y = best_x + p.ppr_mean .* randn(1,dim);
        end
    case 55 % SACOBRA-like smooth bounded step
        y = best_x + tanh(randn(1,dim)) .* (1.5 * max(p.coord_sigma, p.ppr_mean));
        if p.has_box
            mid = (p.lb + p.ub) / 2;
            half = max((p.ub - p.lb) / 2, 1e-8);
            y = mid + half .* tanh((y - mid) ./ half);
        end

    % =================== HYBRID FUSION MODULES 56-70 =====================
    case 56 % Momentum-revert fusion (10+15+6)
        y = y + (0.35 + 0.35*rand) .* (best_x - p.hist_last) .* rand(1,dim);
        y = mutate_r1(y, min(0.5, 2.0*p.mean_pmf), max(p.pulsemin, 1.2*p.ppr_mean), p.mutation_floor);
        imp_idx = find(p.gradjc > mean(p.gradjc));
        if ~isempty(imp_idx)
            keep = pick_subset(imp_idx, max(1, ceil(0.60 * numel(imp_idx))));
            y(keep) = best_x(keep);
        end
    case 57 % VNS momentum corridor (49+10)
        idx = randperm(dim, min(dim, max(2, ceil((0.10 + 0.35*rand) * dim))));
        step = best_x - p.hist_last;
        y(idx) = y(idx) + (0.40 + 0.80*rand) .* step(idx) + ...
            (0.80 + 0.60*rand) .* p.coord_sigma(idx) .* randn(1,numel(idx));
    case 58 % Spline-centroid VNS relay (29+36+49)
        [~,si] = sort(p.refset_vals_k);
        cent = mean(refset(si(1:min(4, dim_refset)),:),1);
        y_pred = cent;
        if size(p.hist_pos,1) > 4
            t = (-4:0)';
            A = [ones(5,1), t, t.^2];
            try
                y_pred = [1,1,1] * ((A'*A + 1e-6*eye(3)) \ (A' * p.hist_pos(end-4:end,:)));
            catch
                y_pred = cent;
            end
        end
        lam = 0.35 + 0.40*rand;
        y = lam * y_pred + (1-lam) * cent + 0.50 * p.coord_sigma .* randn(1,dim);
    case 59 % Elite path-revert bridge (48+15)
        [~,si] = sort(p.refset_vals_k);
        lam = rand;
        y = (1-lam)*refset(si(1),:) + lam*refset(si(min(2,dim_refset)),:);
        y = mutate_r1(y, min(0.45, 2.0*p.mean_pmf), max(p.pulsemin, 0.60*p.ppr_mean), p.mutation_floor);
        imp_idx = find(p.gradjc > mean(p.gradjc));
        if ~isempty(imp_idx)
            ti = pick_subset(imp_idx, max(1, ceil(0.50 * numel(imp_idx))));
            y(ti) = best_x(ti);
        end
    case 60 % Levy-LHS burst blend (30+40+6)
        block_n = min(dim, max(2, ceil((0.15 + 0.35*rand) * dim)));
        idx = randperm(dim, block_n);
        amp = max(p.coord_sigma(idx), p.ppr_mean(idx));
        y(idx) = y(idx) + (0.50 + rand) .* amp .* tanh(levy_rand(block_n, 1.5)) + ...
            (lhs_design(1, block_n) - 0.5) .* (0.60 * amp * 2);
        if rand < 0.50
            y = mutate_r1(y, min(0.35, 1.5*p.mean_pmf), max(p.pulsemin, 0.70*p.ppr_mean), p.mutation_floor);
        end
    case 61 % Weighted elite-trajectory fusion (10+15+36)
        [~,si] = sort(p.refset_vals_k);
        w = rand(1,3); w = w / max(sum(w), 1e-12);
        base = w(1)*best_x + w(2)*refset(si(1),:) + w(3)*refset(si(min(2,dim_refset)),:);
        y = base + 0.25*(best_x - p.hist_last) + 0.35*p.coord_sigma.*randn(1,dim);
    case 62 % Feasible tunnel neighbourhood (50+49)
        [~,si] = sort(p.refset_vals_k);
        n_feas = min(dim_refset, max(2, ceil(0.40 * dim_refset)));
        rho = 0.40 + 0.45*rand;
        y = rho*refset(si(randi(n_feas)),:) + (1-rho)*refset(si(randi([n_feas, dim_refset])),:);
        idx = randperm(dim, min(dim, max(2, ceil(0.20 * dim))));
        y(idx) = y(idx) + (0.50 + rand) .* max(p.pulsemin, p.coord_sigma(idx)) .* tanh(2*randn(1,numel(idx)));
    case 63 % Ensemble-VNS reversion (37+49+15)
        k_par = min(5, dim_refset);
        [~,si] = sort(p.refset_vals_k);
        wr = 1 ./ (1:k_par); wr = wr / sum(wr);
        y = wr * refset(si(1:k_par),:);
        idx = randperm(dim, min(dim, max(2, ceil((0.10 + 0.30*rand)*dim))));
        y(idx) = best_x(idx) + (y(idx)-best_x(idx)).*(0.30 + 0.70*rand) + ...
            (0.80 + 0.40*rand).*p.coord_sigma(idx).*randn(1,numel(idx));
        imp_idx = find(p.gradjc > mean(p.gradjc));
        if ~isempty(imp_idx)
            ti = pick_subset(imp_idx, max(1, ceil(0.45 * numel(imp_idx))));
            y(ti) = 0.5*y(ti) + 0.5*best_x(ti);
        end
    case 64 % LM-tunnel elite injection (46+39+15)
        if ~isempty(p.lm_dirs)
            step_lm = randn(1, size(p.lm_dirs,1)) * p.lm_dirs;
        else
            step_lm = randn(1,dim);
        end
        step_lm = step_lm ./ max(norm(step_lm), 1e-10);
        [~,si] = sort(p.refset_vals_k);
        dir_ab = refset(si(min(2,dim_refset)),:) - refset(si(1),:);
        y = best_x + (0.40 + 0.40*rand)*max(mean(p.coord_sigma),1e-4)*step_lm + 0.35*dir_ab + ...
            0.20*p.coord_sigma.*randn(1,dim);
    case 65 % Surrogate-trajectory LCB probe (54+10+6)
        anchor = 0.60*best_x + 0.40*p.hist_last;
        if size(p.archive_X,1) > 30
            cand = anchor + randn(24,dim) .* max(p.coord_sigma, p.ppr_mean);
            [mu_hat, sig_hat] = rbf_predict_uncertainty(cand, p.archive_X, p.archive_F, 20);
            [~,bi] = min(mu_hat - p.surrogate_lcb_kappa * sig_hat);
            y = cand(bi,:);
        else
            y = anchor - 0.20*(best_x - p.hist_last) + max(p.pulsemin, 0.60*p.ppr_mean).*randn(1,dim);
        end
    case 66 % Opposition path-revert blend (33+48+15)
        [~,si] = sort(p.refset_vals_k);
        if p.has_box
            y_opp = p.lb + p.ub - best_x;
        else
            y_opp = best_x + p.pulsemax * randn(1,dim);
        end
        y = 0.50*y_opp + 0.50*refset(si(1),:) + 0.20*p.coord_sigma.*randn(1,dim);
        imp_idx = find(p.gradjc > mean(p.gradjc));
        if ~isempty(imp_idx)
            ti = pick_subset(imp_idx, max(1, ceil(0.55 * numel(imp_idx))));
            y(ti) = best_x(ti);
        end
    case 67 % Orthogonal block-gradient mix (26+43+49)
        step_null = zeros(1,dim);
        K = min(dim*2, size(p.hist_pos,1)-1);
        if K > 3
            dX = p.hist_pos(end-K:end,:) - p.hist_pos(end,:);
            try
                [~,~,V] = svd(dX,'econ');
                nn = max(1, floor(size(V,2) * 0.12));
                step_null = randn(1,nn) * V(:,end-nn+1:end)';
            catch
                step_null = randn(1,dim);
            end
        end
        y = y + 0.35 * max(mean(p.coord_sigma),1e-4) * step_null;
        bd = randperm(dim, min(dim, max(2, min(20, ceil(0.25*dim)))));
        lr_b = max(mean(p.speed), 5e-3);
        y(bd) = y(bd) - lr_b * grad(bd) .* (0.4 + 0.6*rand(1,numel(bd)));
    case 68 % Twin-DE recombination (21+22+15)
        pool = [refset;best_x;p.besttemp;p.hist_last];
        i3 = randperm(size(pool,1),3);
        F1 = 0.35 + 0.55*rand; CR1 = 0.50 + 0.40*rand;
        mut1 = pool(i3(1),:) + F1*(pool(i3(2),:) - pool(i3(3),:));
        y1 = refset(randi(dim_refset),:);
        m1 = rand(1,dim) < CR1; m1(randi(dim)) = true;
        y1(m1) = mut1(m1);

        xc = refset(randi(dim_refset),:);
        i2 = randperm(size(pool,1),2);
        F2 = 0.35 + 0.55*rand; CR2 = 0.50 + 0.40*rand;
        mut2 = xc + F2*(best_x-xc) + F2*(pool(i2(1),:) - pool(i2(2),:));
        m2 = rand(1,dim) < CR2; m2(randi(dim)) = true;
        y2 = xc; y2(m2) = mut2(m2);

        blend = 0.45 + 0.35*rand;
        y = blend*y1 + (1-blend)*y2 + 0.10*p.coord_sigma.*randn(1,dim);
    case 69 % Chaotic Levy relay (10+28+30)
        zc = rand(1,dim);
        for d = 2:dim
            zc(d) = 4 * zc(d-1) * (1 - zc(d-1));
        end
        y = best_x + (0.25 + 0.55*rand) .* (best_x - p.hist_last) .* (2*zc - 1) + ...
            0.35 * max(p.coord_sigma, p.ppr_mean) .* tanh(levy_rand(dim, 1.3));
    case 70 % Meta-fusion of core winners (10+15+6+49+36)
        [~,si] = sort(p.refset_vals_k);
        m10 = best_x + 0.35*(best_x - p.hist_last).*rand(1,dim);
        m15 = refset(si(1),:);
        imp_idx = find(p.gradjc > mean(p.gradjc));
        if ~isempty(imp_idx)
            ti = pick_subset(imp_idx, max(1, ceil(0.50 * numel(imp_idx))));
            m15(ti) = best_x(ti);
        end
        m6 = mutate_r1(best_x, min(0.40, 2.0*p.mean_pmf), max(p.pulsemin, 0.80*p.ppr_mean), p.mutation_floor);
        idx = randperm(dim, min(dim, max(2, ceil(0.25*dim))));
        m49 = best_x;
        m49(idx) = best_x(idx) + (0.80 + 0.60*rand) .* p.coord_sigma(idx) .* randn(1,numel(idx));
        simplex = refset(si(1:min(5,dim_refset)),:);
        centroid = mean(simplex(1:end-1,:),1);
        m36 = centroid + (1 + rand) * (centroid - simplex(end,:));
        w = max(0.01, [0.28 0.24 0.20 0.16 0.12] + 0.08*randn(1,5)); w = w / sum(w);
        y = w(1)*m10 + w(2)*m15 + w(3)*m6 + w(4)*m49 + w(5)*m36;

    % =================== HISTORY-MODEL MODULES 71-80 =====================
    case 71 % LOESS quadratic surrogate step
        K = min(dim * 3, size(p.hist_pos, 1) - 1);
        if K > 1
            HX = p.hist_pos(end-K:end, :); HF = p.hist_fmin(end-K:end);
            x_ref = HX(end, :); f_ref = HF(end);
            dX = HX - x_ref; dF = HF - f_ref;
            dists_sq = sum(dX.^2, 2);
            mean_dist = mean(dists_sq) + 1e-8;
            WO = diag(exp(-(dists_sq / mean_dist) - ((K:-1:0)' * 0.05)));
            if K >= dim * 2
                dX_model = [dX, dX.^2];   % diagonal curvature terms
            else
                dX_model = dX;
            end
            dXw = WO * dX_model; dFw = WO * dF;
            lambda_r = max(1e-6, 1e-3 * trace(dXw'*dXw) / size(dX_model,2));
            Wa = (dXw'*dXw + lambda_r * eye(size(dX_model,2))) \ (dXw'*dFw);
            gk = Wa(1:dim);
            dx = -max(abs(f_ref) * 0.05, 1e-6) * gk' / (gk'*gk + 1e-8);
            max_step = max(sqrt(mean_dist) * 1.5, 1e-3);
            if norm(dx) > max_step, dx = dx * (max_step / norm(dx)); end
            y = x_ref + dx;
        end
    case 72 % Truncated-SVD step estimation
        K = min(dim * 2, size(p.hist_pos, 1) - 1);
        if K > 1
            HX = p.hist_pos(end-K:end, :); HF = p.hist_fmin(end-K:end);
            x_ref = HX(end, :); f_ref = HF(end);
            dX = HX - x_ref; dF = HF - f_ref;
            [U, S, V] = svd(dX, 'econ');
            s = diag(S);
            s_inv = zeros(size(s));
            keep = s > max(s) * 0.01;
            s_inv(keep) = 1 ./ s(keep);
            gk = V * diag(s_inv) * U' * dF;
            dx = -max(abs(f_ref) * 0.05, 1e-6) * gk' / (gk'*gk + 1e-8);
            max_step = max(sqrt(mean(sum(dX.^2, 2)) + 1e-8) * 1.5, 1e-3);
            if norm(dx) > max_step, dx = dx * (max_step / norm(dx)); end
            y = x_ref + dx;
        end
    case 73 % Partial-least-squares gradient projection
        K = min(dim * 2, size(p.hist_pos, 1) - 1);
        if K > 1
            HX = p.hist_pos(end-K:end, :); HF = p.hist_fmin(end-K:end);
            x_ref = HX(end, :); f_ref = HF(end);
            dX = HX - x_ref; dF = HF - f_ref;
            w = dX' * dF; w = w / norm(w);
            t = dX * w;
            slope = (t' * t + 1e-8) \ (t' * dF);
            dx = (-max(abs(f_ref) * 0.05, 1e-6) / slope) * w';
            max_step = max(sqrt(mean(sum(dX.^2, 2)) + 1e-8) * 1.5, 1e-3);
            if norm(dx) > max_step, dx = dx * (max_step / norm(dx)); end
            y = x_ref + dx;
        end
    case 74 % Dynamic-mode (vector autoregression) extrapolation
        K = min(dim * 2 + 1, size(p.hist_pos, 1) - 1);
        if K > 2
            HX = p.hist_pos(end-K:end, :);
            steps = diff(HX);
            H0 = steps(1:end-1, :); H1 = steps(2:end, :);
            lambda_r = max(1e-6, 1e-3 * trace(H0'*H0) / dim);
            A = (H0'*H0 + lambda_r * eye(dim)) \ (H0'*H1);
            dx = steps(end, :) * A;
            max_step = max(norm(steps(end, :)) * 2.0, 1e-3);
            if norm(dx) > max_step, dx = dx * (max_step / norm(dx)); end
            y = HX(end, :) + dx;
        end
    case 75 % Kernel-ridge RBF surrogate projection
        K = min(dim * 3, size(p.hist_pos, 1) - 1);
        if K > 1
            HX = p.hist_pos(end-K:end, :); HF = p.hist_fmin(end-K:end);
            x_ref = HX(end, :); f_ref = HF(end);
            dX = HX - x_ref; dF = HF - f_ref;
            dists_sq = sum(dX.^2, 2);
            gam = 1 / (mean(dists_sq) + 1e-8);
            D2 = max(dists_sq + dists_sq' - 2*(dX*dX'), 0);
            K_mat = exp(-gam * D2);
            n_hist = size(dX, 1);
            lambda_r = max(1e-6, 1e-3 * trace(K_mat) / n_hist);
            alpha_k = (K_mat + lambda_r * eye(n_hist)) \ dF;
            gk = sum((alpha_k .* 2 .* gam .* exp(-gam * dists_sq)) .* dX, 1);
            dx = -max(abs(f_ref) * 0.05, 1e-6) * gk / (gk*gk' + 1e-8);
            max_step = max(sqrt(mean(dists_sq)) * 1.5, 1e-3);
            if norm(dx) > max_step, dx = dx * (max_step / norm(dx)); end
            y = x_ref + dx;
        end
    case 76 % Koopman (EDMD) trajectory extrapolation
        K = min(dim * 3 + 1, size(p.hist_pos, 1) - 1);
        if K > 2
            HX = p.hist_pos(end-K:end, :);
            Psi = [HX, sin(pi * HX), cos(pi * HX)];   % Fourier lifting
            H0_psi = Psi(1:end-1, :); H1_psi = Psi(2:end, :);
            n_obs = size(Psi, 2);
            lambda_r = max(1e-6, 1e-3 * trace(H0_psi'*H0_psi) / n_obs);
            A_koop = (H0_psi'*H0_psi + lambda_r * eye(n_obs)) \ (H0_psi'*H1_psi);
            next_psi = Psi(end, :) * A_koop;
            dx = next_psi(1:dim) - HX(end, :);
            max_step = max(norm(HX(end, :) - HX(end-1, :)) * 2.0, 1e-3);
            if norm(dx) > max_step, dx = dx * (max_step / norm(dx)); end
            y = HX(end, :) + dx;
        end
    case 77 % Fractional-order (Grunwald-Letnikov) momentum projection
        K = min(dim * 4, size(p.hist_pos, 1) - 1);
        if K > 2
            HX = p.hist_pos(end-K:end, :);
            alpha_frac = 0.8;
            c = ones(K + 1, 1);
            for j = 2:(K + 1)
                c(j) = c(j-1) * (j - 2 - alpha_frac) / (j - 1);
            end
            x_pred = zeros(1, dim);
            for j = 1:K
                x_pred = x_pred - c(j + 1) * HX(end - j + 1, :);
            end
            dx = x_pred - HX(end, :);
            max_step = max(norm(HX(end, :) - HX(end-1, :)) * 1.5, 1e-3);
            if norm(dx) > max_step, dx = dx * (max_step / norm(dx)); end
            y = HX(end, :) + dx;
        end
    case 78 % Gradient-scaled anisotropic mutation
        norm_grad = p.gradjc / max(max(p.gradjc), 1e-8);
        y_mut = mutate_r1(y, p.mean_pmf, p.ppr_mean .* exp(-3 * norm_grad), p.mutation_floor);
        sp = y - p.hist_last;
        momentum_scale = max(mean(p.speed), 1e-15) / max(norm(sp), 1e-8);
        y = y_mut + (sp .* norm_grad) * momentum_scale * rand;
    case 79 % Elastic Langevin reversion
        sp = y - p.hist_last;
        importance_w = p.gradjc / max(max(p.gradjc), 1e-8);
        inertia = sp .* (rand(1, dim) * 0.5 + 0.5);
        spring_force = (best_x - y) .* importance_w .* (rand(1, dim) * 0.8 + 0.2);
        thermal_noise = p.ppr_mean .* randn(1, dim) .* max(abs(y), p.mutation_floor) .* (1 - importance_w);
        y = y + inertia + spring_force + thermal_noise;
    case 80 % Orthogonal null-space momentum
        sp = y - p.hist_last;
        is_sensitive = p.gradjc > mean(p.gradjc);
        sp_norm = norm(sp(is_sensitive));
        if sp_norm > 1e-8
            y(is_sensitive) = p.hist_last(is_sensitive) + ...
                sp(is_sensitive) * (max(mean(p.speed), 1e-15) * rand / sp_norm);
        else
            y(is_sensitive) = best_x(is_sensitive);
        end
        if any(~is_sensitive)
            y(~is_sensitive) = mutate_r1(y(~is_sensitive), p.mean_pmf, ...
                p.ppr_mean(~is_sensitive) * 3, p.mutation_floor);
        end
    otherwise % Custom modules: IDs 81, 82, ...
        y = reshape(p.custom_modules{id - 80}(best_x, refset, grad, p), 1, dim);
end
end

function [MF, MCR, slot] = memory_update(MF, MCR, slot, sF, sCR, sdF, jso)
% L-SHADE success-history memory: weighted Lehmer means of the successful F
% and CR (weights: improvements). jSO averages with the old entry and keeps
% the last entry at 0.9.
if isempty(sF), return; end
w = sdF / max(sum(sdF), realmin);
mF = sum(w .* sF.^2) / max(sum(w .* sF), 1e-12);
mCR = sum(w .* sCR.^2) / max(sum(w .* sCR), 1e-12);
if jso
    mF = (mF + MF(slot)) / 2;
    mCR = (mCR + max(MCR(slot), 0)) / 2;
end
MF(slot) = mF;
if MCR(slot) < 0 || max(sCR) == 0
    MCR(slot) = -1;                    % terminal: CR = 0 from now on
else
    MCR(slot) = mCR;
end
slot = mod(slot, numel(MF) - jso) + 1;
end

function [y, F, CR] = de_phase_trial(id, xc, p, dim)
% DE module trial in the population phase; the parent xc competes with it
% one-to-one. F and CR come from the DE family's success-history memory (as
% in L-SHADE), donors from the whole population. 21: rand/1/bin; 22:
% current-to-pbest/1/bin; 32: one of CoDE's rand/1/bin, rand/2/bin and
% current-to-rand/1; 44: current-to-pbest/1 with the crossover done in the
% eigenbasis of the population's better half (CoBiDE, EA4eig). The phase
% draws only 44 (see phase_drop); the others stay available here.
r = randi(numel(p.de_MF));
if p.de_MCR(r) < 0
    CR = 0;
else
    CR = min(max(p.de_MCR(r) + 0.1*randn, 0), 1);
end
F = 0;
while F <= 0
    F = p.de_MF(r) + 0.1*tan(pi*(rand - 0.5));
end
F = min(F, 1);
X = p.pool_X;
x_pb = p.pool_best(randi(size(p.pool_best, 1)), :);
B = [];
switch id
    case 21
        R = pick_rows(X, 3); v = R(1,:) + F*(R(2,:) - R(3,:));
    case 22
        R = pick_rows(X, 2); v = xc + F*(x_pb - xc) + F*(R(1,:) - R(2,:));
    case 32
        switch randi(3)
            case 1
                R = pick_rows(X, 3); v = R(1,:) + F*(R(2,:) - R(3,:));
            case 2
                R = pick_rows(X, 5); v = R(1,:) + F*(R(2,:) - R(3,:)) + F*(R(4,:) - R(5,:));
            otherwise   % current-to-rand/1: rotation invariant, no crossover
                R = pick_rows(X, 3); v = xc + rand*(R(1,:) - xc) + F*(R(2,:) - R(3,:));
                CR = NaN;
        end
    otherwise   % 44
        R = pick_rows(X, 2); v = xc + F*(x_pb - xc) + F*(R(1,:) - R(2,:));
        B = p.eig_B;
end
if isnan(CR)
    y = v;
elseif isempty(B)
    mask = rand(1,dim) < CR; mask(randi(dim)) = true;
    y = xc; y(mask) = v(mask);
else
    mask = rand(1,dim) < CR; mask(randi(dim)) = true;
    u = xc * B; vb = v * B;
    u(mask) = vb(mask);
    y = u * B';
end
if ~isempty(p.lb), lo = y < p.lb; y(lo) = (p.lb(lo) + xc(lo)) / 2; end   % halfway to the bound
if ~isempty(p.ub), hi = y > p.ub; y(hi) = (p.ub(hi) + xc(hi)) / 2; end
end

function R = pick_rows(X, k)
% k distinct rows of X (with repeats only if X has fewer than k rows)
n = size(X, 1);
if n >= k, R = X(randperm(n, k), :); else, R = X(randi(n, k, 1), :); end
end

function [names, ids] = module_families(n_builtin, n_custom)
% Built-in modules grouped by search mechanism; custom modules form their own family.
names = {'lshade', 'de', 'covariance', 'gradient', 'model', 'recombination', 'perturbation'};
ids = {51, [21 22 32 44 68], [31 45 46 47 52], [18 34 41 43 53 67 73 78 79], ...
    [9 10 16 17 23 24 25 27 28 29 35 42 54 55 65 71 72 74 75 76 77 80], ...
    [5 7 8 14 15 20 37 48 56 59 61 66 70], ...
    [3 4 6 11 12 13 19 26 30 33 36 38 39 40 49 50 57 58 60 62 63 64 69]};
if n_custom > 0
    names{end+1} = 'custom';
    ids{end+1} = n_builtin + (1:n_custom);
end
end

function names = module_catalog()
names = cell(1, 80);
names(3:80) = { ...
    'GEV signal perturbation', 'Inverse-gamma range burst', 'Refset crossover', ...
    'Sparse relative mutation', 'Best crossover recombination', 'Sub-pool revert', ...
    'History gradient jump', 'Trajectory momentum', 'Multi-focal Gaussian probe', ...
    'Batch-best exploitation', 'PSO-like step', 'Crossover-mutation bridge', ...
    'Important-variable reversion', 'Markov-chain directional move', ...
    'Empirical pseudo-inverse projection', 'ADAM gradient step', 'Global PSO step', ...
    'Chained crossover + mutation', 'DE rand/1/bin', 'DE current-to-best/1', ...
    'Subspace PCA pseudo-inverse', 'LOESS-weighted pseudo-inverse', 'Sparse L0 pseudo-gradient', ...
    'Orthogonal null-space exploration', 'Subspace quasi-Newton', 'Local Shepard surrogate', ...
    'Spline momentum', 'Levy flight (Fisher-scaled)', 'Correlated Gaussian (learned C)', ...
    'Composite DE (CoDE)', 'Opposition-based learning', 'Multi-step ADAM walk', ...
    'Trust-region quadratic step', 'Nelder-Mead reflection', 'Multi-parent crossover', ...
    'Coordinate-wise adaptive mutation', 'Stochastic tunneling', 'Latin hypercube refinement', ...
    'Gradient-informed crossover', 'Kernel regression local model', 'Block coordinate descent', ...
    'Covariance-adapted DE', 'Negative-CMA repulsion', 'LM-CMA limited-memory directions', ...
    'xNES natural-gradient step', 'eSS path relinking', 'VNS neighbourhood switching', ...
    'SRES feasible/infeasible blend', 'L-SHADE adaptive DE', 'AMALGAM multimethod fusion', ...
    'Memetic micro-polish proposal', 'Surrogate LCB (BO-style)', 'SACOBRA smooth bounded step', ...
    'Momentum-revert fusion', 'VNS momentum corridor', 'Spline-centroid VNS relay', ...
    'Elite path-revert bridge', 'Levy-LHS burst blend', 'Weighted elite-trajectory fusion', ...
    'Feasible tunnel neighbourhood', 'Ensemble-VNS reversion', 'LM-tunnel elite injection', ...
    'Surrogate-trajectory LCB probe', 'Opposition path-revert blend', ...
    'Orthogonal block-gradient mix', 'Twin-DE recombination', 'Chaotic Levy relay', ...
    'Meta-fusion of core winners', 'LOESS quadratic surrogate step', 'Truncated-SVD step', ...
    'PLS gradient projection', 'Dynamic-mode (VAR) extrapolation', 'Kernel-ridge RBF projection', ...
    'Koopman (EDMD) extrapolation', 'Fractional-order momentum', ...
    'Gradient-scaled anisotropic mutation', 'Elastic Langevin reversion', ...
    'Orthogonal null-space momentum'};
end

% =========================================================================
% HELPER FUNCTIONS
% =========================================================================
function opts = merge_options(opts, user)
if isempty(user), return; end
if ~isstruct(user) || ~isscalar(user)
    error('REvo:badOptions', 'options must be a scalar struct.');
end
fn = fieldnames(user);
for i = 1:numel(fn)
    if ~isfield(opts, fn{i})
        warning('REvo:unknownOption', 'Unknown option "%s" is ignored (see REvo_defaults).', fn{i});
        continue
    end
    opts.(fn{i}) = user.(fn{i});
end
end

function [lb, ub] = check_bounds(lb, ub, dim)
if ~isempty(lb)
    lb = double(lb(:)');
    if isscalar(lb), lb = repmat(lb, 1, dim); end
    if numel(lb) ~= dim, error('REvo:boundSize', 'lb has %d elements, x0 has %d.', numel(lb), dim); end
end
if ~isempty(ub)
    ub = double(ub(:)');
    if isscalar(ub), ub = repmat(ub, 1, dim); end
    if numel(ub) ~= dim, error('REvo:boundSize', 'ub has %d elements, x0 has %d.', numel(ub), dim); end
end
if ~isempty(lb) && ~isempty(ub) && any(lb > ub)
    error('REvo:bounds', 'lb must not exceed ub.');
end
end

function X = clip_bounds(X, lb, ub)
% Clip the rows of X to [lb, ub].
if ~isempty(lb), X = max(X, lb); end
if ~isempty(ub), X = min(X, ub); end
end

function vals = eval_batch(fun, X, cfg, varargin)
% Evaluate the columns of X; returns an [n x 1] column of finite values.
n = size(X, 2);
if cfg.vectorized
    vals = fun(X, varargin{:});
    vals = double(vals(:));
    if numel(vals) ~= n
        error('REvo:objectiveSize', ['The objective returned %d values for %d candidates. ' ...
            'A vectorized objective must return one value per column of X; ' ...
            'set options.vectorized = false for a single-point objective.'], numel(vals), n);
    end
else
    vals = zeros(n, 1);
    if cfg.parallel && n > 1
        parfor i = 1:n
            vals(i) = fun(X(:, i), varargin{:});
        end
    else
        for i = 1:n
            vals(i) = fun(X(:, i), varargin{:});
        end
    end
end
vals(~isfinite(vals)) = cfg.fail_value;
end

function g = sanitize_gradient(g, dim, clip)
g = double(g(:)');
if numel(g) ~= dim
    error('REvo:gradientSize', 'The gradient has %d elements, expected %d.', numel(g), dim);
end
g(~isfinite(g)) = 0;
nrm = norm(g);
if nrm > clip, g = g * (clip / nrm); end
end

function [g, ev] = spsa_gradient(fcols, x, lb, ub)
% Probes are clipped to the bounds; the quotient uses the actual step.
ck = 1e-4;
delta = round(rand(1,numel(x)))*2 - 1;
xp = clip_bounds(x + ck*delta, lb, ub);
xm = clip_bounds(x - ck*delta, lb, ub);
f = fcols([xp', xm']);
dx = xp - xm;
g = zeros(size(x));
ok = dx ~= 0;
g(ok) = (f(1) - f(2)) ./ dx(ok);
ev = 2;
end

function g = fd_gradient_bounded(fcols, x, step, lb, ub)
% Central differences in ONE batched call; one-sided where x sits on a bound.
dim = numel(x);
h = step .* (abs(x) + 1);
Xp = clip_bounds(x + diag(h), lb, ub);     % row k moves coordinate k only
Xm = clip_bounds(x - diag(h), lb, ub);
f = fcols([Xp', Xm']);
dx = diag(Xp) - diag(Xm);
g = zeros(1, dim);
ok = dx ~= 0;
g(ok) = (f(find(ok)) - f(dim + find(ok))) ./ dx(ok); %#ok<FNDSB>
end

function P = sample_points(n, center, lb, ub, has_box, spread)
dim = numel(center);
if n <= 0, P = zeros(0, dim); return; end
if has_box
    P = lb + rand(n, dim) .* (ub - lb);
else
    P = clip_bounds(center + randn(n, dim) .* spread, lb, ub);
end
end

function y = crossover(x1, x2)
alpha = rand(1,numel(x1));
y = alpha.*x1 + (1-alpha).*x2;
end

function y = mutate_r1(x, mu, sigma, floor_abs)
% Relative Gaussian mutation of a random ~mu fraction of the coordinates.
n = numel(x);
j = randperm(n, max(1, ceil(mu*n)));
y = x; y(j) = x(j) + sigma(j).*randn(1,numel(j)).*max(abs(x(j)), floor_abs);
end

function out = pick_subset(pop, k)
out = pop(randperm(numel(pop), min(numel(pop), k)));
end

function idx = roulette(w)
c = cumsum(w(:));
idx = find(rand*c(end) <= c, 1);
if isempty(idx), idx = numel(w); end
end

function r = gev_rand(k, sig, sz)
r = ((-log(rand(sz))).^(-k) - 1)*sig/k;
end

function L = levy_rand(dim, beta)
% Mantegna algorithm for Levy-stable random numbers
sigma_u = (gamma(1+beta)*sin(pi*beta/2)/(gamma((1+beta)/2)*beta*2^((beta-1)/2)))^(1/beta);
L = sigma_u * randn(1, dim) ./ abs(randn(1, dim)).^(1/beta);
end

function X = lhs_design(n, p)
X = zeros(n, p);
for j = 1:p
    X(:, j) = (randperm(n)' - rand(n, 1)) / n;
end
end

function f_preds = rbf_predict_batch(X_query, archive_X, archive_F, k_nn)
k_nn = min(k_nn, size(archive_X,1));
D_sq = sum(X_query.^2,2) + sum(archive_X.^2,2)' - 2*(X_query*archive_X');
[D_sorted, idx_sorted] = sort(D_sq, 2);
D_nn = D_sorted(:,1:k_nn);
W = exp(-D_nn ./ (2*max(D_nn(:,k_nn), 1e-10)));
W = W ./ max(sum(W,2), 1e-10);
f_preds = sum(W .* archive_F(idx_sorted(:,1:k_nn)), 2);
end

function [mu_hat, sig_hat] = rbf_predict_uncertainty(X_query, archive_X, archive_F, k_nn)
if size(archive_X,1) < 2
    mu_hat = zeros(size(X_query,1),1);
    sig_hat = ones(size(X_query,1),1);
    return;
end
k_nn = min(k_nn, size(archive_X,1));
D_sq = sum(X_query.^2,2) + sum(archive_X.^2,2)' - 2*(X_query*archive_X');
[D_sorted, idx_sorted] = sort(D_sq, 2);
D_nn = D_sorted(:,1:k_nn);
W = exp(-D_nn ./ (2*max(D_nn(:,k_nn), 1e-10)));
W = W ./ max(sum(W,2), 1e-12);
f_nn = archive_F(idx_sorted(:,1:k_nn));
mu_hat = sum(W .* f_nn, 2);
sig_hat = sqrt(max(sum(W .* (f_nn - mu_hat).^2, 2), 1e-12));
end

function M = mass_top15(fit, per)
% Selection mass that keeps only the best (1-per) share of the batch.
N = numel(fit); Fmax = max(fit); Fmin = min(fit);
if Fmax == Fmin, M = ones(N,1)/N; return; end
M = (fit-Fmax)./(Fmin-Fmax);
pp = max(1, min(N-1, ceil(per*N)));
[~,POS] = sort(M); M(POS(1:pp)) = 0;
posnow = find(M > 0);
if isempty(posnow), posnow = 1:N; end
fit2 = fit(posnow);
if max(fit2) ~= min(fit2)
    M(posnow) = (fit2-max(fit2))./(min(fit2)-max(fit2));
end
s = sum(M);
if s == 0 || isnan(s), M = ones(N,1)/N; else, M = M./s; end
end

function y = continuous_step(y_raw, anchor, step_env, alpha)
% Smoothly bounds jumps while preserving directionality in each coordinate.
step = step_env .* tanh((y_raw - anchor) ./ max(step_env, 1e-12));
y = alpha * (anchor + step) + (1 - alpha) * y_raw;
end

function y = soft_cap(x, cap)
y = x;
idx = x > cap;
y(idx) = cap + log1p(x(idx) - cap);
end

function s = sres_score(vals, penalty_thr, softcap_obj, pf)
s = pf * soft_cap(vals, softcap_obj) + ...
    (1 - pf) * soft_cap(max(0, vals - penalty_thr), max(1, 0.5 * softcap_obj));
end

function F = cauchy_rand(mu, gam, lo, hi)
F = mu + gam * tan(pi * (rand - 0.5));
if ~isfinite(F), F = mu; end
F = min(max(F, lo), hi);
end

function D = build_lm_dirs(hist_pos, mmax)
D = [];
if size(hist_pos,1) < 3, return; end
dH = diff(hist_pos(max(1,end-50):end,:), 1, 1);
nrm = sqrt(sum(dH.^2,2));
v = nrm > 1e-10;
if ~any(v), return; end
dH = dH(v,:); nrm = nrm(v);
[~,si] = sort(nrm, 'descend');
D = dH(si(1:min(mmax, size(dH,1))),:);
D = D ./ max(vecnorm(D,2,2), 1e-12);
end

function [x_best, f_best, ev] = memetic_polish(fcols, x0, f0, grad, lb, ub, n_steps, probe_scale)
% Gradient line search with orthogonal fallback probes around x0.
x_best = x0; f_best = f0; ev = 0;
gdir = grad;
if norm(gdir) < 1e-12, gdir = randn(size(x0)); end
gdir = gdir ./ max(norm(gdir), 1e-12);
base = min(max(abs(x0), 1e-3), 0.25);
for s = 1:n_steps
    a = probe_scale * 0.5^(s-1);
    x_try = clip_bounds(x_best - a * base .* gdir, lb, ub);
    f_try = fcols(x_try'); ev = ev + 1;
    if f_try < f_best
        x_best = x_try; f_best = f_try;
    else
        x_alt = clip_bounds(x_best + 0.25 * a * base .* randn(size(x0)), lb, ub);
        f_alt = fcols(x_alt'); ev = ev + 1;
        if f_alt < f_best
            x_best = x_alt; f_best = f_alt;
        end
    end
end
end

function [qn, x_new, f_new, ev, good] = qn_step(qn, fcols, x, f, g, lb, ub)
% One L-BFGS step from the incumbent x (row) with its gradient g. The pair
% (x - previous x, g - previous g) updates the curvature memory when it has
% positive curvature. The step d = -H*g is tried at five lengths in one
% batch. good = a step of length >= 0.5 improved f (the model is reliable).
x_new = x; f_new = f; ev = 0; good = false;
g = double(g(:)');
if any(~isfinite(g)) || ~any(g), return; end
if ~isempty(qn.x)
    s = (x - qn.x)'; y = (g - qn.g)';
    if s' * y > 1e-10 * norm(s) * norm(y)
        qn.S = [qn.S, s]; qn.Y = [qn.Y, y];
        if size(qn.S, 2) > qn.m, qn.S(:, 1) = []; qn.Y(:, 1) = []; end
    end
end
qn.x = x; qn.g = g;
if isempty(qn.S), return; end                 % no curvature information yet
if isequal(qn.failed_at, x), return; end      % same point and model as a failed step
d = -lbfgs_times(qn.S, qn.Y, g')';
if d * g' >= 0, return; end                   % not a descent direction
alphas = [1; 0.5; 0.25; 0.1; 2];
X = clip_bounds(x + alphas .* d, lb, ub);
fv = fcols(X'); ev = numel(fv);
[fb, ib] = min(fv(:));
if fb < f
    x_new = X(ib, :); f_new = fb;
    good = alphas(ib) >= 0.5;
    qn.failed_at = [];
else
    qn.failed_at = x;
end
end

function r = lbfgs_times(S, Y, v)
% L-BFGS two-loop recursion: r = H*v for the inverse-Hessian model given by
% the columns of S (steps) and Y (gradient changes).
m = size(S, 2);
a = zeros(1, m);
rho = 1 ./ sum(Y .* S, 1);
q = v;
for i = m:-1:1
    a(i) = rho(i) * (S(:, i)' * q);
    q = q - a(i) * Y(:, i);
end
r = (S(:, m)' * Y(:, m)) / (Y(:, m)' * Y(:, m)) * q;
for i = 1:m
    b = rho(i) * (Y(:, i)' * r);
    r = r + S(:, i) * (a(i) - b);
end
end

function v = field_or_empty(s, name)
if isfield(s, name), v = s.(name)(:); else, v = []; end
end
