function [Dk, Ik] = knn_neighbors_block(norm_m, q_rows, lib_first, lib_last, K, lib_bad, block)
% KNN_NEIGHBORS_BLOCK  The K nearest past rows of many query rows at once (fast path, 2026-10-14).
%
%   [Dk, Ik] = knn_neighbors_block(norm_m, q_rows, lib_first, lib_last, K, lib_bad)
%
%   norm_m    N x d rank-normalised pattern rows (unit length; distance = 1 - dot product, as everywhere in the engine)
%   q_rows    query row indices (n x 1)
%   lib_first first library row (the same for every query)
%   lib_last  last library row of EACH query (n x 1): its own causal end, e.g. t - forecast_len
%   K         neighbours per query
%   lib_bad   [] or N x 1 logical: rows that may never be neighbours (held-out years while tuning)
%   block     queries per matrix product (default 500 on the CPU, 2000 on the GPU)
%
% Returns Dk (n x K) ascending distances and Ik (n x K) absolute row indices: for every query what the former per-day code computed,
% dists = 1 - norm_m(lib_first:lib_last(q), :) * norm_m(q_rows(q), :)'; [Dk, idx] = mink(dists, K); Ik = idx + lib_first - 1,
% but many queries share one matrix product. A query whose library holds fewer than K rows gets Inf / index 0 in the missing places.
%
% GPU (when MATLAB sees one and the problem is large): the GPU only SHORTLISTS K + 6 candidates per query in single precision; their
% distances are then recomputed on the CPU in double precision and the K nearest kept, exact ties ordered by row like mink. So the
% distances and the neighbours are those of the CPU path unless two candidates differ by less than single-precision rounding at
% the K-th place AND the shortlist missed one (practically never). Set environment variable KNN_NO_GPU=1 to force the CPU.
if nargin < 6, lib_bad = []; end
if nargin < 7, block = []; end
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
kk = min(K, L);

if use_gpu() && double(n) * double(L) > 2e7
    if isempty(block), block = 2000; end
    Kc = min(K + 6, L);                          % shortlist size
    Pg = gpuArray(single(P));
    badg = gpuArray(bad);
    colsg = gpuArray(single(cols));
    for b0 = 1:block:n
        r = b0:min(b0 + block - 1, n);
        Qg = gpuArray(single(norm_m(q_rows(r), :)));
        D = 1 - Qg * Pg';
        lim = gpuArray(single(lib_last(r) - lib_first + 1));
        D(colsg > lim | badg) = inf;
        [dg, ixg] = mink(D, Kc, 2);
        cand = gather(ixg);                       % relative library rows, |r| x Kc
        valid = isfinite(gather(dg));
        % exact double-precision distances of the candidates, then the K nearest (ties by row, as mink on the CPU)
        Q = norm_m(q_rows(r), :);
        dd = inf(numel(r), Kc);
        for c = 1:Kc
            v = valid(:, c);
            dd(v, c) = 1 - sum(Q(v, :) .* P(cand(v, c), :), 2);
        end
        [cand_s, o1] = sort(cand, 2);            % by row first ...
        dd = dd(sub2ind(size(dd), repmat((1:numel(r))', 1, Kc), o1));
        [dd_s, o2] = sort(dd, 2);                % ... then a stable sort by distance keeps equal distances in row order
        ii_s = cand_s(sub2ind(size(cand_s), repmat((1:numel(r))', 1, Kc), o2));
        Dk(r, 1:kk) = cast(dd_s(:, 1:kk), 'like', norm_m);
        Ik(r, 1:kk) = ii_s(:, 1:kk) + lib_first - 1;
    end
else
    if isempty(block), block = 500; end
    for b0 = 1:block:n
        r = b0:min(b0 + block - 1, n);
        D = 1 - norm_m(q_rows(r), :) * P';
        D(cols > (lib_last(r) - lib_first + 1) | bad) = inf;   % each query: only its own past, never a held-out row
        [d, ix] = mink(D, kk, 2);
        Dk(r, 1:kk) = d;
        Ik(r, 1:kk) = ix + lib_first - 1;
    end
end
Ik(~isfinite(Dk)) = 0;
end

function tf = use_gpu()
persistent ok
if isempty(ok)
    ok = false;
    if ~strcmp(getenv('KNN_NO_GPU'), '1')
        try
            ok = gpuDeviceCount('available') > 0;
        catch
            ok = false;
        end
    end
end
tf = ok;
end
