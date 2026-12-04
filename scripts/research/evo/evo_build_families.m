function evo_build_families(src, dst)
% EVO_BUILD_FAMILIES  The family datasets (evo_families.m) of every asset: _work/evo/<dst>/<ASSET>_evo.mat from _work/evo/<src>,
% same rows, roles and returns, Z = one column per family. The file also keeps the map back to the inputs (fam_A, fam_c over
% fam_src_names), which evo_family_to_inputs.m uses to turn a family strategy into a strategy on the inputs. Run after
% prep_evo_data (train_assets.py does).
if nargin < 1 || isempty(src), src = 'data'; end
if nargin < 2 || isempty(dst), dst = 'data_fam'; end
root = fileparts(mfilename('fullpath'));
work = fullfile(root, '..', '_work', 'evo');
if ~exist(fullfile(work, dst), 'dir'), mkdir(fullfile(work, dst)); end
old = dir(fullfile(work, dst, '*_evo.mat'));
for i = 1:numel(old), delete(fullfile(old(i).folder, old(i).name)); end
files = dir(fullfile(work, src, '*_evo.mat'));
for i = 1:numel(files)
    S = load(fullfile(files(i).folder, files(i).name));
    nm = cellstr(strtrim(string(S.feature_names(:))));
    [Zf, fn, A, c] = evo_families(double(S.Z), nm, double(S.role(:)));
    S.fam_src_names = nm(:)'; S.fam_A = A; S.fam_c = c;
    S.Z = Zf; S.feature_names = fn(:)';
    G = numel(fn); S.mu = zeros(1, G); S.sd = ones(1, G); S.good = true(1, G);
    save(fullfile(work, dst, files(i).name), '-struct', 'S');
end
fprintf('evo_build_families: %d assets, %d inputs -> %d families (%s)\n', numel(files), numel(nm), G, dst);
end
