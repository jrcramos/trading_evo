function xt = evo_family_to_inputs(x, fam, fam_names, target_names)
% EVO_FAMILY_TO_INPUTS  The same strategy written on the inputs. x = genome on the families fam_names ([w; bias; dead-band; gain;
% smoothing], score = Zf w / sqrt(G) + bias, the families a run kept after its dropped prefixes); fam = the asset's family file
% (fields fam_A, fam_c, fam_src_names, feature_names: evo_build_families.m). Because Zf = Z A + c,
%   score = Z (A w) / sqrt(G) + c w / sqrt(G) + bias,
% returned as a genome on target_names (score = Z w' / sqrt(numel(target_names)) + bias'). Every input with a weight must be among
% target_names.
x = x(:); G = numel(fam_names);
all_f = cellstr(string(fam.feature_names(:)));
[ok, col] = ismember(fam_names, all_f);
if ~all(ok), error('evo_family_to_inputs: unknown family %s', strjoin(fam_names(~ok), ', ')); end
A = fam.fam_A(:, col); c = fam.fam_c(col);
w = x(1:G);
wi = A * w / sqrt(G);                                       % weight per source input, on the unscaled score
src = cellstr(string(fam.fam_src_names(:)));
[ok, loc] = ismember(src, target_names);
if any(~ok & wi ~= 0), error('evo_family_to_inputs: %s missing from the target inputs', strjoin(src(~ok & wi ~= 0), ', ')); end
Ft = numel(target_names);
xt = zeros(Ft + 4, 1);
xt(loc(ok)) = wi(ok) * sqrt(Ft);
xt(Ft + 1) = x(G + 1) + c(:)' * w / sqrt(G);
xt(Ft + 2:Ft + 4) = x(G + 2:G + 4);
end
