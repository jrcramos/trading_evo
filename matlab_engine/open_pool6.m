function pool = open_pool6()
% Ensure exactly one shared-memory thread pool with 6 workers is open.
% Thread workers share memory (no per-worker copy of the ensemble), and a fixed size keeps RAM bounded.
% Anything else (process pool, wrong worker count) is closed first. Pair every call with close_pool().
    if ~isempty(getCurrentTask())   % already inside a parpool worker (perm_search.m): no nested pool, the loops run serially here
        pool = [];
        return;
    end
    pool = gcp('nocreate');
    if ~isempty(pool) && (~isa(pool, 'parallel.ThreadPool') || pool.NumWorkers ~= 6)
        delete(pool);
        pool = [];
    end
    if isempty(pool)
        try
            pool = parpool('Threads', 6);
        catch ME
            fprintf('Parallel pool notice: %s (falling back to serial execution)\n', ME.message);
            pool = [];
        end
    end
end
