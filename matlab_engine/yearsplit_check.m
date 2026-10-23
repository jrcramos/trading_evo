function yearsplit_check(asset_name)
% YEARSPLIT_CHECK  Stop when data/yearsplit.txt holds another asset's year permutation.
% The file is shared by every asset (core/training_split.py writes the asset's picked permutation before each training run and stamps it
% with asset=<ASSET> since 2026-10-23). Training or calibrating on another asset's years would break the fixed-permutation rule
% silently, so a stamp that names another asset is an error. A file without a stamp (written before 2026-10-23) is accepted.
txt = fileread(fullfile('data', 'yearsplit.txt'));
tok = regexp(txt, 'asset=([A-Za-z0-9_]+)', 'tokens', 'once');
if isempty(tok)
    fprintf('[yearsplit] notice: data/yearsplit.txt carries no asset stamp; assuming it belongs to %s\n', upper(char(asset_name)));
    return;
end
norm = @(a) regexprep(upper(char(a)), '^BTCUSDT$', 'BTC');
if ~strcmp(norm(tok{1}), norm(asset_name))
    error('yearsplit:mismatch', 'data/yearsplit.txt holds the year permutation of %s, not %s: write %s''s first (core/training_split.py).', ...
        tok{1}, upper(char(asset_name)), upper(char(asset_name)));
end
end
