function [p5, p25, p75, p95, info] = apply_range_override(asset_name, anchor_date, anchor_price, forecast_len, p5, p25, p75, p95)
% APPLY_RANGE_OVERRIDE  Swap the forecast fan's P5 / P25 / P75 / P95 for the mixture-of-experts range.
%
% Python (core/moe_engine.py, write_range_override) writes data/<ASSET>_range_override.json just before MATLAB runs: the 21-bar price paths of
% the 5%, 25%, 75% and 95% quantiles of a volatility-routed mixture of experts, anchored at the last CLOSED bar. Out of time (2016-2026) that
% range scored 5.2% better than the KNN analog band and was calibrated about as well; see ASSET_OPTIMIZATION_PLAYBOOK.md. The KNN's own
% median and mean paths (the direction call and the take-profit) are NOT touched, only the four band lines, and with them everything that
% derives from the band: the stop-loss, the scalp levels, the "Forecast Range" line and the forecast picture.
%
% The override is used only when it provably describes the same bar as the features: same asset, same last-closed-bar date, same anchor
% price (to 0.05%), the right number of points, finite positive prices in non-decreasing order p5 <= p25 <= p75 <= p95. Otherwise the KNN
% band is kept and info.note says why. A missing file (models not trained, range switched off) is the normal fallback.
%
%   [p5, p25, p75, p95, info] = apply_range_override(asset_name, anchor_date, anchor_price, forecast_len, p5, p25, p75, p95)
%   p*   column vectors of the KNN band prices (length >= forecast_len; only the first forecast_len entries are replaced)
%   info.source  'moe' or 'knn';  info.note  a short reason;  info.trained_through  date of the models' last training row
    info = struct('source', 'knn', 'note', 'no range override file', 'trained_through', '');
    f = fullfile('data', [asset_name '_range_override.json']);
    if ~isfile(f)
        return;
    end
    try
        o = jsondecode(fileread(f));
        if ~strcmpi(char(o.asset), asset_name)
            error('file is for %s', char(o.asset));
        end
        want = datestr(anchor_date, 'yyyy-mm-dd');
        if ~strcmp(char(o.as_of), want)
            error('range describes the bar of %s but the features end at %s', char(o.as_of), want);
        end
        if abs(double(o.anchor_price) / double(anchor_price) - 1) > 5e-4
            error('anchor price %.6g differs from %.6g', double(o.anchor_price), double(anchor_price));
        end
        n = forecast_len;
        names = {'p5', 'p25', 'p75', 'p95'};
        v = cell(1, 4);
        for k = 1:4
            v{k} = double(o.(names{k})(:));
            if numel(v{k}) ~= n || any(~isfinite(v{k})) || any(v{k} <= 0)
                error('%s has %d points or non-finite / non-positive prices (need %d)', names{k}, numel(v{k}), n);
            end
        end
        if any(v{1} > v{2} + 1e-9 * v{2}) || any(v{2} > v{3} + 1e-9 * v{3}) || any(v{3} > v{4} + 1e-9 * v{4})
            error('quantile paths are not ordered p5 <= p25 <= p75 <= p95');
        end
        p5(1:n) = v{1};
        p25(1:n) = v{2};
        p75(1:n) = v{3};
        p95(1:n) = v{4};
        info.source = 'moe';
        info.note = 'mixture-of-experts range';
        if isfield(o, 'trained_through') && ~isempty(o.trained_through)
            info.trained_through = char(o.trained_through);
        end
    catch ME
        info.source = 'knn';
        info.note = ['range override ignored: ' ME.message];
    end
end
