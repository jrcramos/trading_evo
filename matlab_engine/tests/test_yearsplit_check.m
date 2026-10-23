function tests = test_yearsplit_check
% yearsplit_check.m: data/yearsplit.txt stamped with another asset must stop training / calibration.
tests = functiontests(localfunctions);
end

function setup(tc)
tc.TestData.engine = fileparts(fileparts(mfilename('fullpath')));
addpath(tc.TestData.engine);
tc.TestData.dir = tempname;
mkdir(fullfile(tc.TestData.dir, 'data'));
tc.TestData.old = cd(tc.TestData.dir);
end

function teardown(tc)
cd(tc.TestData.old);
rmdir(tc.TestData.dir, 's');
rmpath(tc.TestData.engine);
end

function write(txt)
fid = fopen(fullfile('data', 'yearsplit.txt'), 'w');
fprintf(fid, '%s', txt);
fclose(fid);
end

function test_own_stamp_passes(tc)
write(sprintf('train=2016,2017\nval=2018\ntest=2019\nasset=ETH\n'));
yearsplit_check('ETH');
yearsplit_check('eth');
verifyTrue(tc, true);
end

function test_another_assets_stamp_stops(tc)
write(sprintf('train=2016,2017\nval=2018\ntest=2019\nasset=ETH\n'));
verifyError(tc, @() yearsplit_check('BTC'), 'yearsplit:mismatch');
end

function test_btc_and_btcusdt_are_the_same_asset(tc)
write(sprintf('train=2016,2017\nval=2018\ntest=2019\nasset=BTC\n'));
yearsplit_check('BTCUSDT');
verifyTrue(tc, true);
end

function test_unstamped_file_is_accepted(tc)
write(sprintf('train=2016,2017\nval=2018\ntest=2019\n'));
yearsplit_check('GOLD');
verifyTrue(tc, true);
end
