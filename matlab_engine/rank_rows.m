function R = rank_rows(X)
% RANK_ROWS  Ranks within every row, ties sharing their mean rank: the same numbers as tiedrank(X')' (fast path, 2026-10-14).
%
%   R = rank_rows(X)
%
% tiedrank ranks one column at a time in a loop; on whole-history pattern matrices (SP500: ~25,000 rows of up to 770 values) that
% loop is a large part of a training. Here all rows are sorted at once and every run of equal values gets the mean of its
% positions, (first + last) / 2, which is exactly tiedrank's sum(ranks) / ntied. NaN gets rank NaN and the other values of its
% row are ranked among themselves, as in tiedrank. X must be real (the engine never passes complex values).
% Tested identical to tiedrank (ties, NaN, +-Inf, +-0) and ~1.5-5x faster. A GPU version was also identical but not faster on
% tie-heavy rows (the transfers cost what the sort saves), so the ranking stays on the CPU.
[n, d] = size(X);
if n == 0 || d == 0
    R = zeros(n, d);
    return;
end
[s, ord] = sort(X, 2);                          % ascending, NaN last
pos = repmat(1:d, n, 1);
starts = [true(n, 1), s(:, 2:end) ~= s(:, 1:end-1)];   % a new run of equal values starts here (NaN ~= NaN: each NaN alone)
ends = [s(:, 1:end-1) ~= s(:, 2:end), true(n, 1)];     % a run ends here
first = cummax(pos .* starts, 2);               % first position of the run each place belongs to
last_m = pos;
last_m(~ends) = d + 1;
last = fliplr(cummin(fliplr(last_m), 2));      % last position of that run
avg = (first + last) / 2;
R = zeros(n, d);
R(sub2ind([n, d], repmat((1:n)', 1, d), ord)) = avg;
R(isnan(X)) = NaN;
end
