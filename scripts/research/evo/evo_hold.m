function v = evo_hold(D, role)
% EVO_HOLD  1x SPOT buy-and-hold (no funding, no costs): the average over the assets of the annualised log growth on one role's years.
v = 0;
for a = 1:numel(D)
    m = D(a).role == role;
    v = v + sum(log(max(1 + D(a).r(m), 0.01))) / D(a).yrs(role);
end
v = v / numel(D);
end
