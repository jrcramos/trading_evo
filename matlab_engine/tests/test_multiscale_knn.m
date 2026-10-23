function tests = test_multiscale_knn
% Unit tests for multiscale_knn.m (weekly / monthly KNN). Run: runtests('matlab_engine/tests/test_multiscale_knn.m')
tests = functiontests(localfunctions);
end

function setupOnce(tc)
here = fileparts(mfilename('fullpath'));
tc.TestData.engine = fileparts(here);
addpath(tc.TestData.engine);
rng(7);
% Synthetic crypto-like series (a bar every calendar day) and an equity-like one (weekdays only), 12 years each.
d0 = datenum(2012, 1, 2);
dn_c = (d0:d0 + 12 * 365)';
tc.TestData.dn_c = dn_c;
tc.TestData.c_c = 100 * exp(cumsum(0.03 * randn(numel(dn_c), 1)));
dn_e = dn_c(~ismember(weekday(dn_c), [1 7]));
tc.TestData.dn_e = dn_e;
tc.TestData.c_e = 100 * exp(cumsum(0.01 * randn(numel(dn_e), 1)));
end

function teardownOnce(tc)
rmpath(tc.TestData.engine);
end

function test_future_cannot_change_the_forecast(tc)
% Causality: scrambling every price after the anchor must leave both readings bit-for-bit unchanged.
for s = {'weekly', 'monthly'}
    for kind = {'c', 'e'}
        dn = tc.TestData.(['dn_' kind{1}]);
        c = tc.TestData.(['c_' kind{1}]);
        a = numel(c) - 400;
        fc = dn(a + 1:a + 21);
        o1 = multiscale_knn(dn, c, a, s{1}, fc, struct('every_day', strcmp(kind{1}, 'c')));
        c2 = c;
        c2(a + 1:end) = c2(a + 1:end) .* exp(0.5 * randn(numel(c) - a, 1));
        o2 = multiscale_knn(dn, c2, a, s{1}, fc, struct('every_day', strcmp(kind{1}, 'c')));
        verifyTrue(tc, o1.available);
        verifyEqual(tc, o2.path_mean, o1.path_mean);
        verifyEqual(tc, o2.path_median, o1.path_median);
        verifyEqual(tc, o2.analogs_up_pct, o1.analogs_up_pct);
    end
end
end

function test_light_mode_gives_the_same_numbers(tc)
dn = tc.TestData.dn_e;
c = tc.TestData.c_e;
a = numel(c) - 100;
fc = dn(a + 1:a + 21);
o1 = multiscale_knn(dn, c, a, 'weekly', fc);
o2 = multiscale_knn(dn, c, a, 'weekly', fc, struct('light', true));
verifyEqual(tc, o2.path_mean, o1.path_mean);
verifyEqual(tc, o2.ret_median_pct, o1.ret_median_pct);
verifyEmpty(tc, o2.top);
end

function test_crypto_from_a_friday_needs_three_weekly_bars(tc)
% The user's case: 21 daily bars of a 24/7 asset from a Friday close = exactly 3 weekly closes, the anchor's week is finished.
dn = tc.TestData.dn_c;
c = tc.TestData.c_c;
a = find(weekday(dn) == 6, 1, 'last') - 28;          % a Friday with 21 bars after it
fc = dn(a) + (1:21);
o = multiscale_knn(dn, c, a, 'weekly', fc, struct('every_day', true));
verifyEqual(tc, o.H, 3);
verifyEqual(tc, o.last_bar_date, datestr(dn(a), 'yyyy-mm-dd'));
verifyEqual(tc, o.knot_dates{end}, datestr(dn(a) + 21, 'yyyy-mm-dd'));
% The spline goes exactly through the predicted Friday closes.
verifyEqual(tc, o.path_mean([7 14 21]), o.knot_mean, 'RelTol', 1e-10);
verifyEqual(tc, o.path_median([7 14 21]), o.knot_median, 'RelTol', 1e-10);
end

function test_weeks_end_on_the_anchor_and_month_unfinished_is_left_out(tc)
dn = tc.TestData.dn_e;
c = tc.TestData.c_e;
a = find(weekday(dn) == 2, 1, 'last') - 30;          % a Monday
fc = dn(a + 1:a + 21);
o = multiscale_knn(dn, c, a, 'weekly', fc);
verifyEqual(tc, o.last_bar_date, datestr(dn(a), 'yyyy-mm-dd'));         % the anchor closes its own week (no restart from last Friday)
verifyEqual(tc, o.last_bar_close, c(a));
verifyEqual(tc, o.knot_dates{1}, datestr(dn(a) + 7, 'yyyy-mm-dd'));     % each predicted week is a full week after the anchor
verifyEqual(tc, o.H, 5);                                                 % 21 weekday bars from a Monday reach 5 Mondays ahead
m = multiscale_knn(dn, c, a, 'monthly', fc);
v = datevec(dn(a));
last_month_end = datenum(v(1), v(2), 1) - 1;
verifyLessThanOrEqual(tc, datenum(m.last_bar_date, 'yyyy-mm-dd'), last_month_end);
verifyGreaterThanOrEqual(tc, datenum(m.knot_dates{end}, 'yyyy-mm-dd'), fc(end));
end

function test_band_is_ordered_around_the_median(tc)
for kind = {'c', 'e'}
    dn = tc.TestData.(['dn_' kind{1}]);
    c = tc.TestData.(['c_' kind{1}]);
    a = numel(c) - 250;
    for s = {'weekly', 'monthly'}
        o = multiscale_knn(dn, c, a, s{1}, dn(a + 1:a + 21), struct('every_day', strcmp(kind{1}, 'c')));
        B = [o.path_p5; o.path_p25; o.path_median; o.path_p75; o.path_p95];
        verifyTrue(tc, all(diff(B, 1, 1) >= 0, 'all'));
        verifyTrue(tc, all(diff([o.knot_p5; o.knot_p25; o.knot_median; o.knot_p75; o.knot_p95], 1, 1) >= 0, 'all'));
        verifyLessThan(tc, o.ret_p5_pct, o.ret_p95_pct);
    end
end
end

function test_too_little_history_is_reported_not_guessed(tc)
dn = tc.TestData.dn_c;
c = tc.TestData.c_c;
a = 400;                                             % about 13 months: far too few monthly windows
o = multiscale_knn(dn, c, a, 'monthly', dn(a + 1:a + 21), struct('every_day', true));
verifyFalse(tc, o.available);
verifyNotEmpty(tc, o.note);
end
