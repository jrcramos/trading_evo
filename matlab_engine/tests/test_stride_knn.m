function tests = test_stride_knn
% Unit tests for stride_knn.m (2- to 6-bar stride KNNs). Run: runtests('matlab_engine/tests/test_stride_knn.m')
tests = functiontests(localfunctions);
end

function setupOnce(tc)
here = fileparts(mfilename('fullpath'));
tc.TestData.engine = fileparts(here);
addpath(tc.TestData.engine);
rng(11);
tc.TestData.c = 100 * exp(cumsum(0.015 * randn(3000, 1)));
end

function teardownOnce(tc)
rmpath(tc.TestData.engine);
end

function test_future_cannot_change_the_forecast(tc)
c = tc.TestData.c;
for k = 2:6
    a = 2400;
    o1 = stride_knn(c, a, k);
    c2 = c;
    c2(a + 1:end) = c2(a + 1:end) .* exp(0.4 * randn(numel(c) - a, 1));
    o2 = stride_knn(c2, a, k, struct('light', true));
    verifyTrue(tc, o1.available);
    verifyEqual(tc, o2.path_mean, o1.path_mean);
    verifyEqual(tc, o2.path_p95, o1.path_p95);
    verifyEqual(tc, o2.analogs_up_pct, o1.analogs_up_pct);
end
end

function test_cache_gives_identical_results(tc)
c = tc.TestData.c;
for k = [2 4 6]
    cache = stride_knn_cache(c, k);
    for a = [900 1700 2600 numel(c)]
        o1 = stride_knn(c, a, k, struct('light', true));
        o2 = stride_knn(c, a, k, struct('light', true, 'cache', cache));
        verifyEqual(tc, o2.available, o1.available);
        verifyEqual(tc, o2.path_mean, o1.path_mean, 'AbsTol', 1e-9);
        verifyEqual(tc, o2.path_median, o1.path_median, 'AbsTol', 1e-9);
        verifyEqual(tc, o2.ret_p5_pct, o1.ret_p5_pct, 'AbsTol', 1e-9);
    end
end
end

function test_analogs_are_apart_and_finished(tc)
c = tc.TestData.c;
a = 2500;
dn = (1:numel(c))';
o = stride_knn(c, a, 3, struct('dn', dn));
idx = cellfun(@(t) datenum(t.date, 'yyyy-mm-dd'), o.top);          % dn = bar index, so the date is the end bar
verifyTrue(tc, all(abs(idx(:) - idx(:)') + 21 * eye(numel(idx)) >= 21, 'all'));
verifyLessThanOrEqual(tc, max(idx), a - 21);                         % every analog's 21-bar outcome finished by the anchor
verifyEqual(tc, o.K, 20);
end

function test_band_ordered_and_path_starts_next_bar(tc)
c = tc.TestData.c;
o = stride_knn(c, 2000, 5);
B = [o.path_p5; o.path_p25; o.path_median; o.path_p75; o.path_p95];
verifyTrue(tc, all(diff(B, 1, 1) >= 0, 'all'));
verifyEqual(tc, numel(o.path_mean), 21);
verifyEqual(tc, o.ret_mean_pct, (o.path_mean(end) / c(2000) - 1) * 100, 'AbsTol', 1e-12);
end

function test_too_little_history_is_reported_not_guessed(tc)
o = stride_knn(tc.TestData.c, 400, 6);
verifyFalse(tc, o.available);
verifyNotEmpty(tc, o.note);
end
