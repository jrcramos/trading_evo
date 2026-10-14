function perm_search(asset, workdirs, n_workers)
% PERM_SEARCH  Train an asset once per year permutation, in parallel, in ONE MATLAB instance with a parpool (user, 2026-10-13).
%
%   perm_search('GOLD', {'.../perm5', '.../perm6', ...}, 5)
%
% Opens a process parpool of n_workers (default 5); each worker cd's into its own copy of the engine folder (prepared by
% core/permutation_search.py: the scripts, the price files and data/yearsplit.txt of that permutation) and runs perm_train.m there,
% so permutations never share yearsplit.txt, the model file or the walk-forward export. Inside a worker the trainings' own parfor
% loops run serially (no nested pool, see open_pool6.m); each worker gets an equal share of the cores for MATLAB's built-in
% multithreading (matrix products, sorting). Each folder gets perm_status.txt: DONE or the error message.
if nargin < 3 || isempty(n_workers), n_workers = 5; end
asset = upper(char(asset));
if n_workers <= 1
    % One permutation at a time in THIS MATLAB (2026-10-14): each training keeps its own 6-thread pool for the day loops
    % (open_pool6.m) and one GPU context. A parpool worker runs those loops serially and every worker that touches the GPU
    % reserves ~3 GB, so for one worker this is both faster and lighter than a 1-worker process pool.
    home = pwd;
    t0 = tic;
    for k = 1:numel(workdirs)
        run_one(asset, workdirs{k}, []);
        cd(home);
    end
    fprintf('PERM_SEARCH_DONE %s %d permutations (%.1f min, in this MATLAB)\n', asset, numel(workdirs), toc(t0) / 60);
    return;
end
p = gcp('nocreate');
if ~isempty(p) && (~isa(p, 'parallel.ProcessPool') || p.NumWorkers ~= n_workers), delete(p); p = []; end
if isempty(p), parpool('Processes', n_workers); end
cleanup = onCleanup(@() delete(gcp('nocreate'))); %#ok<NASGU>
n_threads = max(1, floor(feature('numcores') / n_workers));
t0 = tic;
parfor k = 1:numel(workdirs)
    run_one(asset, workdirs{k}, n_threads);
end
fprintf('PERM_SEARCH_DONE %s %d permutations (%.1f min)\n', asset, numel(workdirs), toc(t0) / 60);
end

function run_one(asset, wd, n_threads)
if ~isempty(n_threads), maxNumCompThreads(n_threads); end
cd(wd);
st = fopen(fullfile(wd, 'perm_status.txt'), 'w'); fprintf(st, 'RUNNING'); fclose(st);
try
    log_txt = evalc('perm_train(asset)');
    msg = 'DONE';
catch ME
    log_txt = getReport(ME, 'extended', 'hyperlinks', 'off');
    for s = ME.stack'   % the report can lose the stack of an error raised inside evalc / a parfor; write it out
        log_txt = sprintf('%s\n  at %s (line %d) in %s', log_txt, s.name, s.line, s.file);
    end
    msg = ['ERROR: ' ME.message];
end
fid = fopen(fullfile(wd, 'matlab.log'), 'w'); fprintf(fid, '%s', log_txt); fclose(fid);
st = fopen(fullfile(wd, 'perm_status.txt'), 'w'); fprintf(st, '%s', msg); fclose(st);
end
