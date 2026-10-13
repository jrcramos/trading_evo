function close_pool()
% Close any open parallel pool so the next job starts from a clean, empty state. Safe to call when none is open.
    if ~isempty(getCurrentTask()), return; end   % inside a parpool worker: the pool belongs to the client (perm_search.m)
    try
        p = gcp('nocreate');
        if ~isempty(p)
            delete(p);
        end
    catch
    end
end
