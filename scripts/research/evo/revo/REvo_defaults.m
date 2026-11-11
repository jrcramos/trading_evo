function opts = REvo_defaults(dim)
%REVO_DEFAULTS  Default options for REvo.
%
%   opts = REvo_defaults(dim) returns every option REvo understands, with
%   its default value, for a problem with dim variables. Pass REvo a struct
%   holding only the fields you want to change; the rest come from here.
%   An unknown field name triggers a warning, so typos do not go unnoticed.
%
%   Settings set to Inf or 0 below are switched off.
%
%   See also REvo.

if nargin < 1 || isempty(dim), dim = 10; end

% ---------------------------------------------------------------- budget
opts.maxevals   = 120e6;  % maximum number of objective evaluations
opts.maxiter    = 18000;  % maximum number of generations
opts.max_time   = Inf;    % wall-clock limit in seconds
opts.target_f   = -Inf;   % stop as soon as fmin <= target_f
opts.seed       = [];     % rng seed ('twister'); [] leaves the rng as is

% ---------------------------------------------------------------- output
opts.display          = 1;   % print a status line every N generations (0 = silent)
opts.checkpoint_file  = '';  % .mat file the info struct is saved to ('' = off)
opts.checkpoint_every = 2;   % generations between checkpoint saves

% ---------------------------------------------------- objective evaluation
opts.vectorized = true;   % fun accepts a [dim x n] batch (one candidate per column)
opts.parallel   = false;  % with vectorized = false: evaluate candidates in parfor
opts.fail_value = 1e20;   % value that replaces NaN / Inf objective values

% -------------------------------------------------------------- gradient
% In the member phase the gradient is refreshed only in generations in
% which some member draws the gradient family, at most every grad_refresh
% generations; its cost is charged to those members' trials.
opts.grad_refresh = 5;          % fewest generations between gradient refreshes
opts.grad_cost    = [];         % evaluations charged per user gradient call ([] = 2*dim+1)
opts.grad_clip    = sqrt(dim);  % gradient norm is clipped to this value (Inf = off)
opts.fd_step      = 1e-5;       % relative step for grad_fun = 'fd'
opts.quasi_newton = true;       % L-BFGS steps from each fresh 'fd' or user gradient (not SPSA)

% ------------------------------------------------------------ population
% The member phase's population; its size does not depend on the budget. It
% grows by half on a stall, up to pop_max.
opts.pop_n       = [];    % members at the start ([] = 10*sqrt(dim), within 40..200)
opts.pop_max     = [];    % largest population after stalls ([] = 4 * pop_n)
opts.refset_size = min(20, max(10, floor(dim / 2)));  % elite members the point-moving modules draw from
opts.age_max     = 50;    % generations without improvement after which a member of the
                          % worse half is re-seeded around an elite member
opts.member_paths   = false; % true: every member keeps its own path (its last
                          % member_history accepted points); the model modules extrapolate it
                          % and the modules' step sizes follow it. false: they use the best's
opts.member_history = 30; % accepted points each member keeps

% ---------------------------------------------------------------- islands
opts.islands    = 8;      % islands the members form (each has its own best, the path of
                          % that best and its own donors)
opts.island_min = 14;     % fewest members per island (fewer islands for small populations)
opts.T_mig      = 20;     % generations between migrations of each island's best to the
                          % next island along a ring (0 = off)

% ------------------------------------------------------ member strategies
opts.modules        = 3:80;  % built-in module IDs that may be used (see README)
opts.custom_modules = {};    % cell of handles y = f(best_x, refset, grad, state), IDs 81, 82, ...
opts.strategy_update = 'baseline';  % 'baseline': a member's family probability moves by
                             % strategy_rate times (gain per evaluation minus the generation's
                             % mean gain per evaluation); 'lrp': toward the family by
                             % strategy_rate times the gain, away by strategy_fail_rate after a
                             % failure
opts.strategy_rate  = 0.2;   % step of a member's family probabilities
opts.strategy_fail_rate = 0.02;  % ('lrp') share of a family's probability a member moves to
                             % the other families after a failed trial with it
opts.strategy_pmin  = 0.02;  % smallest probability of each family in a member's strategy
opts.social_age     = 10;    % generations without improvement after which a member blends
                             % half of the strategy of a member that gains often into its own
opts.winner_memory  = 30;    % recent front winners (trials that moved the best) whose
                             % strategies stagnating and re-seeded members copy
opts.anchor_init    = 0.5;   % starting probability that a member makes its trial from its
                             % island's best instead of from itself (its anchor)
opts.anchor_rate    = 0.2;   % step of the anchor toward the choice made, times (gain per
                             % evaluation minus the generation's mean)
opts.chain          = true;  % a member whose trial improved it may make a second trial
opts.chain_init     = 0.3;   % starting chain probability of every member
opts.chain_rate     = 0.2;   % step of the chain probability (chained gain minus the
                             % generation's mean first-trial gain)
opts.p_explore      = 0.1;   % chance of a uniform module choice inside the drawn family

% ------------------------------------------------- learning schedule
opts.T_cov  = 10;   % generations between covariance (CMA-style) updates
opts.T_sens = 40;   % generations between gradient-sensitivity ranking updates

% ------------------------------------- stalls and the population phase
% A stall is less than stall_tol progress of both the best and the
% population's first quartile over stall_window generations, measured in
% units of the population's spread (first quartile minus best). It pulls
% every member's strategy halfway back to uniform and grows the population.
% After handoff_stalls stalls the run goes on in the population phase for
% the remaining budget: a fresh population of phase_np * dim members
% (uniform in the box, plus the best point), one trial per member and
% generation from the competing families, shrinking linearly to the end of
% the budget (L-SHADE's population size reduction). In the phase a stall is
% less than stall_tol relative progress of the best and the population's
% median; it soft-resets the module choice.
opts.stall_window   = 20;      % generations over which progress is measured
opts.stall_tol      = 0.01;    % progress over stall_window that counts as a stall
opts.handoff_stalls = 2;       % stalls after which the population phase starts (0 = never)
opts.phase_np       = 18;      % population per dimension at the start of the phase
opts.phase_ramp     = 10000;   % evaluations per dimension at which the phase population is
                               % full size; with a smaller budget it is smaller in proportion

% ------------------------------------------------------ module internals
opts.shade_variant       = 'lshade'; % module 51: 'lshade' or 'jso' (Brest et al. 2017)
opts.max_eval_archive    = 2000;  % evaluated points kept for the surrogate modules
opts.surrogate_lcb_kappa = 2.0;   % exploration weight of the surrogate LCB modules
opts.softcap_obj         = 1e6;   % (module 50) objective values above this are log-compressed
opts.penalty_threshold   = 1e8;   % (module 50) values above this are treated as penalty / failure
opts.sres_pf             = 0.65;  % (module 50) weight of objective vs. penalty part
opts.mutation_floor      = 1e-3;  % relative mutations use max(|x|, mutation_floor) as scale
opts.continuity_alpha    = 0.45;  % blend of the continuity-smoothing modules

% ---------------------------------------------------- memetic polish
opts.local_every       = 10;    % generations between gradient line-search polishes of the best (0 = off)
opts.local_steps       = 6;     % line-search steps per polish
opts.local_probe_scale = 0.15;  % first line-search step, relative to |x| (capped at 0.25)

% ----------------------------------------------------------- warm start
opts.info = [];  % info struct from a previous REvo run (or checkpoint) to continue from
end
