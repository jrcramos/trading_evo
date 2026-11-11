function evo_progress(tags, every)
% EVO_PROGRESS  While runs are going: score each run's best every `every` generations from its checkpoint (evo_snapshots) and print
% the latest line plus the best held-out generation so far. Safe to call during a run (reads the checkpoint only).
if nargin < 2 || isempty(every), every = 1; end
if ischar(tags), tags = {tags}; end
p = @(v) 100 * (exp(v) - 1);
for i = 1:numel(tags)
    try
        T = evo_snapshots(tags{i}, {}, every);
    catch ME
        fprintf('%s: not readable yet (%s)\n', tags{i}, ME.message);
        continue
    end
    r = height(T);
    [~, ib] = max(T.heldout_avg);
    fprintf('%s: gen %d, %d evals, %d inputs | train %+.1f val %+.1f test %+.1f | best held-out gen %d (%d inputs): train %+.1f val %+.1f test %+.1f | beat spot hold: val %d, test %d gens\n', ...
        tags{i}, T.generation(r), T.evals(r), T.inputs(r), p(T.train(r)), p(T.validation(r)), p(T.test(r)), T.generation(ib), ...
        T.inputs(ib), p(T.train(ib)), p(T.validation(ib)), p(T.test(ib)), sum(T.validation > T.hold_validation), ...
        sum(T.test > T.hold_test));
end
end
