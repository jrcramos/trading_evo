function out = trading_days_after(anchor_dn, n, every_day)
% TRADING_DAYS_AFTER  datenums of the n bars that follow the bar dated anchor_dn.
%   Crypto (every_day = true) has a bar for every calendar day. Every other asset skips weekends and the US exchange
%   holidays below, the same rule and list as core/horizon.py (tests/test_multiscale.py checks that the lists match).
%   After 2027 the list runs out and holidays are ignored: a target date can then be one bar early.
HOLIDAYS = {'2026-01-01', '2026-01-19', '2026-02-16', '2026-04-03', '2026-05-25', '2026-06-19', '2026-07-03', '2026-09-07', ...
    '2026-11-26', '2026-12-25', ...
    '2027-01-01', '2027-01-18', '2027-02-15', '2027-03-26', '2027-05-31', '2027-06-18', '2027-07-05', '2027-09-06', ...
    '2027-11-25', '2027-12-24'};
anchor_dn = floor(double(anchor_dn));
if every_day
    out = anchor_dn + (1:n);
    return;
end
hol = datenum(HOLIDAYS, 'yyyy-mm-dd');
out = zeros(1, n);
d = anchor_dn;
k = 0;
while k < n
    d = d + 1;
    wd = weekday(d);
    if wd == 1 || wd == 7 || any(hol == d), continue; end
    k = k + 1;
    out(k) = d;
end
end
