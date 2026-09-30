function close_pool()
% Close any open parallel pool so the next job starts from a clean, empty state. Safe to call when none is open.
    try
        p = gcp('nocreate');
        if ~isempty(p)
            delete(p);
        end
    catch
    end
end
