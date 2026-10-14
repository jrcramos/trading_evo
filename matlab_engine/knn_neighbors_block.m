function [Dk, Ik] = knn_neighbors_block(norm_m, q_rows, lib_first, lib_last, K, lib_bad, block)
% KNN_NEIGHBORS_BLOCK  The K nearest past rows of many query rows at once (fast path, 2026-10-13).
%
%   [Dk, Ik] = knn_neighbors_block(norm_m, q_rows, lib_first, lib_last, K, lib_bad)
%
%   norm_m    N x d rank-normalised pattern rows (unit length; distance = 1 - dot product, as everywhere in the engine)
%   q_rows    query row indices (n x 1)
%   lib_first first library row (the same for every query)
%   lib_last  last library row of EACH query (n x 1): its own causal end, e.g. t - forecast_len
%   K         neighbours per query
%   lib_bad   [] or N x 1 logical: rows that may never be neighbours (held-out years while tuning)
%   block     queries per matrix product (default 500; RAM ~ block x N x 8 bytes)
%
% Returns Dk (n x K) ascending distances and Ik (n x K) absolute row indices: for every query exactly what the former per-day code
% computed, dists = 1 - norm_m(lib_first:lib_last(q), :) * norm_m(q_rows(q), :)'; [Dk, idx] = mink(dists, K); Ik = idx + lib_first - 1,
% but many queries share one matrix product (multithreaded BLAS) instead of one matrix-vector product per day. The summation order
% of the dot products differs, so a distance can differ in its last digit (~1e-16) and an exact tie can rarely swap order.
% A query whose library holds fewer than K rows gets Inf distances / index 0 in the missing places.
if nargin < 6, lib_bad = []; end
if nargin < 7 || isempty(block), block = 500; end
q_rows = q_rows(:);
lib_last = lib_last(:);
n = numel(q_rows);
Dk = inf(n, K, 'like', norm_m);
Ik = zeros(n, K);
if n == 0, return; end
max_last = max(lib_last);
if max_last < lib_first, return; end
P = norm_m(lib_first:max_last, :);
L = size(P, 1);
bad = false(1, L);
if ~isempty(lib_bad)
    bad = reshape(lib_bad(lib_first:max_last), 1, L);
end
cols = 1:L;
for b0 = 1:block:n
    r = b0:min(b0 + block - 1, n);
    D = 1 - norm_m(q_rows(r), :) * P';
    D(cols > (lib_last(r) - lib_first + 1) | bad) = inf;   % each query: only its own past, never a held-out row
    kk = min(K, L);
    [d, ix] = mink(D, kk, 2);
    Dk(r, 1:kk) = d;
    Ik(r, 1:kk) = ix + lib_first - 1;
end
Ik(~isfinite(Dk)) = 0;
end
