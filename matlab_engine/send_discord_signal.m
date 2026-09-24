% send_discord_signal.m
% Sends the latest trade signal summary and future forecast plot (PNG) to Discord webhook.
% Upgraded with professional Rich Embed formatting (color-coded cards, inline metrics,
% embedded forecast chart, and leverage risk tables) plus text chunk fallback.

function success = send_discord_signal(asset_name, webhook_url)
    if nargin < 1 || isempty(asset_name)
        try
            asset_name = evalin('base', 'asset_name');
        catch
            asset_name = 'BTC';
        end
    end
    if nargin < 2 || islogical(webhook_url) || (~ischar(webhook_url) && ~isstring(webhook_url))
        webhook_url = '';
    else
        webhook_url = char(webhook_url);
    end
    if nargin >= 1 && contains(asset_name, 'http')
        webhook_url = asset_name;
        asset_name = 'BTC';
    end
    asset_name = upper(char(asset_name));

    success = false;
    card_file   = fullfile('data', [asset_name '_last_card_text.txt']);
    if ~exist(card_file, 'file'), card_file = fullfile('data', 'last_card_text.txt'); end
    signal_file = fullfile('data', [asset_name '_last_signal.mat']);
    if ~exist(signal_file, 'file'), signal_file = fullfile('data', 'last_signal.mat'); end
    img_file    = fullfile('data', [asset_name '_forecast.png']);
    if ~exist(img_file, 'file'), img_file = 'future_forecast.png'; end
    json_file   = fullfile('data', [asset_name '_discord_payload.json']);

    % Default bot identity
    bot_username = sprintf('OmniKNN™ %s Advisor', asset_name);
    bot_avatar_url = 'https://raw.githubusercontent.com/spothq/cryptocurrency-icons/master/128/color/btc.png';
    use_rich_embed = true;

    % Load settings overrides from data/app_settings.txt if present
    settings_file = fullfile('data', 'app_settings.txt');
    if exist(settings_file, 'file')
        try
            fid_s = fopen(settings_file, 'r');
            if fid_s ~= -1
                while ~feof(fid_s)
                    line_s = strtrim(fgetl(fid_s));
                    if isempty(line_s) || startsWith(line_s, '%') || startsWith(line_s, '#'), continue; end
                    parts_s = strsplit(line_s, '=');
                    if length(parts_s) == 2
                        k_s = strtrim(parts_s{1});
                        v_s = strtrim(parts_s{2});
                        switch lower(k_s)
                            case 'discord_webhook_url'
                                if isempty(webhook_url) && ~isempty(v_s)
                                    webhook_url = v_s;
                                end
                            case 'discord_bot_name'
                                if ~isempty(v_s), bot_username = v_s; end
                            case 'discord_avatar_url'
                                if ~isempty(v_s), bot_avatar_url = v_s; end
                            case 'discord_rich_embed'
                                use_rich_embed = strcmpi(v_s, 'true') || strcmp(v_s, '1');
                        end
                    end
                end
                fclose(fid_s);
            end
        catch
        end
    end

    if isempty(webhook_url)
        webhook_url = 'https://discord.com/api/webhooks/1545482976702238787/b3lOdHEkXuCmdeVArwlbDxu1N9t14QkxpiUzs0tdqD4canyBoGMoYneYJ1F_8vY3arAN';
    end

    % Load active signals webhook URL for crossposting non-ABSTAIN signals
    active_signals_url = '';
    if exist(settings_file, 'file')
        try
            fid_a = fopen(settings_file, 'r');
            if fid_a ~= -1
                while ~feof(fid_a)
                    line_a = strtrim(fgetl(fid_a));
                    if isempty(line_a) || startsWith(line_a, '%') || startsWith(line_a, '#'), continue; end
                    parts_a = strsplit(line_a, '=');
                    if length(parts_a) == 2
                        k_a = strtrim(parts_a{1});
                        v_a = strtrim(parts_a{2});
                        if strcmpi(k_a, 'discord_active_signals_webhook_url') && ~isempty(v_a)
                            active_signals_url = v_a;
                        end
                    end
                end
                fclose(fid_a);
            end
        catch
        end
    end
    % Fallback: hardcoded active signals webhook
    if isempty(active_signals_url)
        active_signals_url = 'https://discord.com/api/webhooks/1552365508387536897/EblGfJ8SxrNbw7uLNT0RHFn4nn6PNGu320iGZ9nwycJfICo2b1sl3ixG3ZeAljWd8KPV';
    end

    % 1. Try sending Rich Embed first
    if use_rich_embed && exist(signal_file, 'file')
        try
            loaded = load(signal_file, 'signal');
            if isfield(loaded, 'signal')
                s = loaded.signal;
                success = send_rich_embed(s, webhook_url, bot_username, bot_avatar_url, img_file, json_file);
                if success
                    % Strictly filter out ANY abstain signal before crossposting to active signals channel
                    is_active_trade = false;
                    if isfield(s, 'direction_final') && s.direction_final ~= 0
                        is_active_trade = true;
                    end
                    if isfield(s, 'actionable_direction') && s.actionable_direction == 0
                        is_active_trade = false;
                    end
                    if isfield(s, 'actionable_recommendation')
                        rec_chk = upper(char(s.actionable_recommendation));
                        if contains(rec_chk, 'ABSTAIN') || contains(rec_chk, 'SKIP') || contains(rec_chk, 'NO TRADE') || contains(rec_chk, 'NO_TRADE')
                            is_active_trade = false;
                        end
                    end
                    if isfield(s, 'card_text')
                        c_chk = upper(char(s.card_text));
                        if contains(c_chk, 'ACTIONABLE ADVICE:   ABSTAIN') || contains(c_chk, 'ACTIONABLE ADVICE: ABSTAIN')
                            is_active_trade = false;
                        end
                    end

                    if ~isempty(active_signals_url) && is_active_trade
                        try
                            active_ok = send_rich_embed(s, active_signals_url, bot_username, bot_avatar_url, img_file, json_file);
                            if active_ok
                                fprintf('[Discord] Active signal crossposted to active-signals channel for %s.\n', asset_name);
                            end
                        catch ME_active
                            fprintf('[Discord] Warning: Failed to crosspost active signal: %s\n', ME_active.message);
                        end
                    end
                    return;
                end
            end
        catch ME_embed
            fprintf('[Discord] Notice: Rich embed generation encountered an issue (%s). Falling back to text mode.\n', ME_embed.message);
        end
    end

    % 2. Fallback: Text Chunk Mode
    success = send_text_chunks(card_file, signal_file, webhook_url, bot_username, bot_avatar_url, img_file, json_file);

    % Crosspost text fallback to active signals channel strictly if active trade (not ABSTAIN)
    if success && ~isempty(active_signals_url)
        try
            loaded_fb = load(signal_file, 'signal');
            if isfield(loaded_fb, 'signal')
                s_fb = loaded_fb.signal;
                is_active_fb = false;
                if isfield(s_fb, 'direction_final') && s_fb.direction_final ~= 0
                    is_active_fb = true;
                end
                if isfield(s_fb, 'actionable_direction') && s_fb.actionable_direction == 0
                    is_active_fb = false;
                end
                if isfield(s_fb, 'actionable_recommendation')
                    rec_fb = upper(char(s_fb.actionable_recommendation));
                    if contains(rec_fb, 'ABSTAIN') || contains(rec_fb, 'SKIP') || contains(rec_fb, 'NO TRADE') || contains(rec_fb, 'NO_TRADE')
                        is_active_fb = false;
                    end
                end
                if is_active_fb
                    send_text_chunks(card_file, signal_file, active_signals_url, bot_username, bot_avatar_url, img_file, json_file);
                    fprintf('[Discord] Active signal (text) crossposted to active-signals channel for %s.\n', asset_name);
                end
            end
        catch
        end
    end
end

% =========================================================================
% Rich Embed Delivery
% =========================================================================
function success = send_rich_embed(s, webhook_url, bot_username, bot_avatar_url, img_file, json_file)
    success = false;
    if isfield(s, 'asset') && ~isempty(s.asset)
        asset_name = s.asset;
    else
        asset_name = 'BTC';
    end

    % Load TimesFM forecast data if available
    has_tfm = false;
    tfm_fc = struct();
    tfm_vol = struct();
    tfm_val = struct();
    tfm_file = fullfile('data', [asset_name '_timesfm_forecast.json']);
    if ~exist(tfm_file, 'file')
        tfm_file = fullfile('..', 'matlab_engine', 'data', [asset_name '_timesfm_forecast.json']);
    end
    if exist(tfm_file, 'file')
        try
            tfm_raw = fileread(tfm_file);
            tfm_json = jsondecode(tfm_raw);
            if isfield(tfm_json, 'timesfm_forecast') && isfield(tfm_json, 'timesfm_validation')
                has_tfm = true;
                tfm_fc = tfm_json.timesfm_forecast;
                tfm_val = tfm_json.timesfm_validation;
                if isfield(tfm_json, 'timesfm_volatility')
                    tfm_vol = tfm_json.timesfm_volatility;
                end
            end
        catch
        end
    end

    % Parse card_text if available for detailed strings
    card_text = '';
    if isfield(s, 'card_text')
        card_text = s.card_text;
    elseif exist(fullfile('data', 'last_card_text.txt'), 'file')
        try
            card_text = fileread(fullfile('data', 'last_card_text.txt'));
        catch
        end
    end

    lines = strsplit(strtrim(card_text), newline);
    tp_str = ''; sl_str = ''; rr_str = ''; liq_str = ''; advice_str = ''; status_str = '';
    exp_move_str = ''; omni_move_str = ''; fc_range_str = ''; in_table = false;
    table_rows = {};

    for i = 1:length(lines)
        ln = strtrim(lines{i});
        if startsWith(ln, 'Take-Profit:'), tp_str = strtrim(extractAfter(ln, 'Take-Profit:'));
        elseif startsWith(ln, 'Stop-Loss:'), sl_str = strtrim(extractAfter(ln, 'Stop-Loss:'));
        elseif startsWith(ln, 'Risk:Reward:'), rr_str = strtrim(extractAfter(ln, 'Risk:Reward:'));
        elseif startsWith(ln, 'Liquidation:'), liq_str = strtrim(extractAfter(ln, 'Liquidation:'));
        elseif startsWith(ln, 'ACTIONABLE ADVICE:'), advice_str = strtrim(extractAfter(ln, 'ACTIONABLE ADVICE:'));
        elseif startsWith(ln, 'STATUS:'), status_str = strtrim(extractAfter(ln, 'STATUS:'));
        elseif contains(ln, 'OmniKNN Consensus:'), omni_move_str = strtrim(extractAfter(ln, 'OmniKNN Consensus:'));
        elseif startsWith(ln, 'Expected Move:'), exp_move_str = strtrim(extractAfter(ln, 'Expected Move:'));
        elseif startsWith(ln, 'Forecast Range:'), fc_range_str = strtrim(extractAfter(ln, 'Forecast Range:'));
        elseif contains(ln, 'Multiplier') && contains(ln, 'Leveraged TP')
            in_table = true; continue;
        elseif in_table && startsWith(ln, '===')
            in_table = false;
        elseif in_table && ~startsWith(ln, '---') && ~isempty(ln)
            parts = strsplit(ln);
            if length(parts) >= 7
                mult  = parts{1};
                ltp   = parts{2};
                lsl   = parts{3};
                lpr   = parts{4};
                ldist = parts{5};
                lcush = parts{6};
                rass  = strjoin(parts(7:end), ' ');
                table_rows{end+1} = sprintf('%-4s %-8s %-8s %-12s %-8s %-8s %s', mult, ltp, lsl, lpr, ldist, lcush, rass);
            elseif length(parts) >= 6
                mult = parts{1};
                ltp  = parts{2};
                lsl  = parts{3};
                lpr  = parts{4};
                lbuf = parts{5};
                rass = strjoin(parts(6:end), ' ');
                table_rows{end+1} = sprintf('%-4s %-8s %-8s %-12s %-8s %s', mult, ltp, lsl, lpr, lbuf, rass);
            end
        end
    end

    if isempty(advice_str)
        if s.direction_final == 1, advice_str = 'LONG ▲';
        elseif s.direction_final == -1, advice_str = 'SHORT ▼';
        else, advice_str = 'ABSTAIN / SKIP ⊘';
        end
    end

    % Determine if advice is ABSTAIN
    is_abstain_embed = contains(upper(advice_str), 'ABSTAIN') || contains(upper(advice_str), 'SKIP') || contains(upper(advice_str), 'NO TRADE') || contains(upper(advice_str), 'NO_TRADE');
    if isfield(s, 'actionable_recommendation')
        rec_emb = upper(char(s.actionable_recommendation));
        if contains(rec_emb, 'ABSTAIN') || contains(rec_emb, 'SKIP') || contains(rec_emb, 'NO TRADE') || contains(rec_emb, 'NO_TRADE')
            is_abstain_embed = true;
        end
    end
    if isfield(s, 'actionable_direction') && s.actionable_direction == 0
        is_abstain_embed = true;
    end

    % Build Embed
    embed = struct();
    if ~is_abstain_embed && s.direction_final == 1
        embed.title = sprintf('🟢 %s LIVE SIGNAL — %s', asset_name, advice_str);
        embed.color = 65416; % hex2dec('00FF88') Vivid Green
    elseif ~is_abstain_embed && s.direction_final == -1
        embed.title = sprintf('🔴 %s LIVE SIGNAL — %s', asset_name, advice_str);
        embed.color = 16724838; % hex2dec('FF3366') Vivid Red
    else
        if has_tfm && isfield(tfm_val, 'filter_contrarian_short') && tfm_val.filter_contrarian_short
            embed.title = sprintf('🟡 %s MARKET REGIME — ABSTAIN (Short Scalp Guarded) ⊘', asset_name);
        else
            embed.title = sprintf('🟡 %s MARKET REGIME — %s', asset_name, advice_str);
        end
        embed.color = 16755200; % hex2dec('FFAA00') Amber Gold
    end

    regime_names = {'LOW VOLATILITY (Regime 1)', 'MEDIUM VOLATILITY (Regime 2)', 'HIGH VOLATILITY (Regime 3)'};
    if isfield(s, 'current_regime') && s.current_regime >= 1 && s.current_regime <= 3
        r_str = regime_names{s.current_regime};
    else
        r_str = 'Unknown Regime';
    end
    if has_tfm && isfield(tfm_vol, 'predicted_avg_volatility')
        r_str = sprintf('%s (%.1f%% Fwd Vol • %s)', r_str, tfm_vol.predicted_avg_volatility, tfm_vol.vol_trend);
    end

    agree_cnt = s.num_agree;
    act_cnt = s.num_active;
    pct_agree = (agree_cnt / max(act_cnt, 1)) * 100;
    exit_d = s.exit_date;

    embed.description = sprintf('**Actionable Advice:** `%s` • **Consensus:** `%d/%d Agree (%.1f%%)`\n**Regime:** `%s` • **Confidence:** `%.1f%%`\n**Horizon:** `21 Days (Exit by %s)`', ...
        advice_str, agree_cnt, act_cnt, pct_agree, r_str, s.confidence * 100, exit_d);

    fields = [];
    fields = [fields, struct('name', '💵 Entry Price', 'value', sprintf('`%s`', format_usd(s.entry_price)), 'inline', true)];
    if ~isempty(tp_str)
        fields = [fields, struct('name', '🎯 Take-Profit', 'value', sprintf('`%s`', tp_str), 'inline', true)];
    end
    if ~isempty(sl_str)
        fields = [fields, struct('name', '🛑 Stop-Loss', 'value', sprintf('`%s`', sl_str), 'inline', true)];
    end
    if isfield(s, 'liq_price') && s.liq_price > 0
        if isfield(s, 'liq_dist_pct')
            fields = [fields, struct('name', '💥 Liquidation', 'value', sprintf('`%s` (`%+0.1f%%`)', format_usd(s.liq_price), s.liq_dist_pct), 'inline', true)];
        else
            fields = [fields, struct('name', '💥 Liquidation', 'value', sprintf('`%s`', format_usd(s.liq_price)), 'inline', true)];
        end
    elseif ~isempty(liq_str) && ~contains(liq_str, 'N/A')
        fields = [fields, struct('name', '💥 Liquidation', 'value', sprintf('`%s`', liq_str), 'inline', true)];
    end
    if ~isempty(rr_str)
        fields = [fields, struct('name', '⚖️ Risk:Reward', 'value', sprintf('`%s`', rr_str), 'inline', true)];
    end
    if isfield(s, 'max_safe_leverage')
        fields = [fields, struct('name', '🛡️ Max Safe Lev', 'value', sprintf('`%dx` (No Liq Hazard)', s.max_safe_leverage), 'inline', true)];
    end
    if isfield(s, 'recommended_leverage')
        fields = [fields, struct('name', '💡 Rec. Leverage', 'value', sprintf('`2x - %dx`', s.recommended_leverage), 'inline', true)];
    end

    % 21-Day Forecast Projection
    if isempty(omni_move_str)
        if isfield(s, 'predicted_mean') && isfield(s, 'entry_price') && ~isempty(s.predicted_mean)
            omni_move_str = sprintf('%+.2f%%', (s.predicted_mean(end) - s.entry_price) / s.entry_price * 100);
        elseif ~isempty(exp_move_str)
            omni_move_str = exp_move_str;
        end
    end
    if isempty(fc_range_str) && isfield(s, 'predicted_p5') && isfield(s, 'predicted_p95') && ~isempty(s.predicted_p5)
        fc_range_str = sprintf('$%s (P5) -> $%s (P95)', format_usd_int(s.predicted_p5(end)), format_usd_int(s.predicted_p95(end)));
    end

    if ~isempty(fc_range_str) || ~isempty(exp_move_str) || ~isempty(omni_move_str) || has_tfm
        if has_tfm
            fc_val = sprintf('• **Expected Move (70/30 Blended):** `%+.2f%%`\n• **OmniKNN Move:** `%s`\n• **Neural Network Forecast:** `%+.2f%% (%s)`\n• **Forecast Range:** `%s`', ...
                tfm_val.blended_return_pct, omni_move_str, tfm_fc.predicted_return_pct, tfm_fc.predicted_direction, fc_range_str);
        else
            fc_val = sprintf('• **Expected Move:** `%s`\n• **Forecast Range:** `%s`', exp_move_str, fc_range_str);
        end
        if isfield(s, 'funding_acc_pct') && isfield(s, 'daily_funding')
            fc_val = sprintf('%s\n• **21-Day Funding Discount:** `%+.2f%%` asset (`%+.2f%%` at %dx)', ...
                fc_val, -s.funding_acc_pct, -s.funding_acc_pct * s.leverage, s.leverage);
        end
        fields = [fields, struct('name', '📊 21-Day Forecast Projection', 'value', fc_val, 'inline', false)];
    end

    % Leverage Risk Table
    if ~isempty(table_rows)
        has_cushion = (length(strsplit(table_rows{1})) >= 7);
        if has_cushion
            header = sprintf('%-4s %-8s %-8s %-12s %-8s %-8s %s', 'Mult', 'Lev TP', 'Lev SL', 'Liq Price', 'Liq Dist', 'SL Cush', 'Risk Assessment');
        else
            header = sprintf('%-4s %-8s %-8s %-12s %-8s %s', 'Mult', 'Lev TP', 'Lev SL', 'Liq Price', 'Buffer', 'Risk Assessment');
        end
        t_text = strjoin([header; table_rows'], newline);
        table_field_val = sprintf('```text\n%s\n```', t_text);
        if isfield(s, 'max_safe_leverage') && isfield(s, 'leverage') && s.max_safe_leverage < s.leverage
            table_field_val = sprintf('%s\n🚨 **HAZARD ALERT:** Active %dx leverage triggers liquidation BEFORE Stop-Loss! Use ≤%dx leverage.', ...
                table_field_val, s.leverage, s.max_safe_leverage);
        end
        fields = [fields, struct('name', '⚡ Leverage Risk Analysis (Range: 2x - 7x)', 'value', table_field_val, 'inline', false)];
    end

    % Kelly Sizing
    if isfield(s, 'margin_quarter') && isfield(s, 'capital') && s.margin_quarter > 0
        k_val = sprintf('• **Quarter Kelly (25%%):** Margin: `%s` | Notional: `%s` | `%.4f %s`\n• **Half Kelly (50%%):**    Margin: `%s` | Notional: `%s` | `%.4f %s`\n• **Full Kelly (100%%):**   Margin: `%s` | Notional: `%s` | `%.4f %s`', ...
            format_usd(s.margin_quarter), format_usd(s.notional_quarter), s.btc_size_quarter, asset_name, ...
            format_usd(s.margin_half), format_usd(s.notional_half), s.btc_size_half, asset_name, ...
            format_usd(s.margin_full), format_usd(s.notional_full), s.btc_size_full, asset_name);
        fields = [fields, struct('name', sprintf('💰 Kelly Position Sizing (Capital = %s)', format_usd(s.capital)), 'value', k_val, 'inline', false)];
    end

    % Optional limit-entry dip-buying setup
    if isfield(s, 'dip_direction') && s.dip_direction ~= 0
        dip_val = sprintf('• **Limit Entry:** `%s`\n• **Take-Profit:** `%s`\n• **Stop-Loss:** `%s`\n• **Risk:Reward:** `1 : %.2f`', ...
            format_usd(s.dip_entry), format_usd(s.dip_tp), format_usd(s.dip_sl), s.dip_rr);
        if isfield(s, 'dip_liq_price') && s.dip_liq_price > 0
            dip_val = sprintf('%s\n• **Liquidation:** `%s`', dip_val, format_usd(s.dip_liq_price));
        end
        fields = [fields, struct('name', '💡 Optional Limit-Entry Dip Setup', 'value', dip_val, 'inline', false)];
    end

    % Optional range micro-scalp setup
    if isfield(s, 'scalp_direction') && s.scalp_direction ~= 0
        if has_tfm && isfield(tfm_val, 'filter_contrarian_short') && tfm_val.filter_contrarian_short && s.scalp_direction == -1
            scalp_val = sprintf('• **Status:** ⚠️ **SHORT SCALP BLOCKED / GUARDED**\n• **Neural Network Momentum:** `%+.2f%% (%s)`\n• **Risk Advisory:** OmniKNN detects chop but Neural Network forecasts upward expansion. Shorting range lows has high contrarian squeeze risk. Short scalps suppressed.\n• **Recommended Bias:** Await range breakout or limit dip-buy.', ...
                tfm_fc.predicted_return_pct, tfm_fc.predicted_direction);
            fields = [fields, struct('name', '💡 Range Micro-Scalp (Protected)', 'value', scalp_val, 'inline', false)];
        else
            scalp_val = sprintf('• **Direction:** `%s`\n• **Take-Profit:** `%s`\n• **Stop-Loss:** `%s`\n• **Risk:Reward:** `1 : %.2f`', ...
                ternary(s.scalp_direction == 1, 'LONG ▲', 'SHORT ▼'), format_usd(s.scalp_tp), format_usd(s.scalp_sl), s.scalp_rr);
            if isfield(s, 'scalp_liq_price') && s.scalp_liq_price > 0
                scalp_val = sprintf('%s\n• **Liquidation:** `%s`', scalp_val, format_usd(s.scalp_liq_price));
            end
            fields = [fields, struct('name', '💡 Optional Range-Bound Micro-Scalp', 'value', scalp_val, 'inline', false)];
        end
    end

    % Neural Network & Forward Volatility Validation
    if has_tfm
        tfm_f_val = sprintf('• **Neural Network 21d:** `%+.2f%% [%s]`\n• **Forward Volatility (21d):** `%.1f%% annualized (%s)`\n• **Consensus Agreement:** `%s`\n• **70/30 Blended Return:** `%+.2f%%`\n• **Conviction Multiplier:** `%.2fx`', ...
            tfm_fc.predicted_return_pct, tfm_fc.predicted_direction, ...
            tfm_vol.predicted_avg_volatility, tfm_vol.vol_trend, ...
            tfm_val.agreement, tfm_val.blended_return_pct, tfm_val.confidence_multiplier);
        if isfield(tfm_val, 'filter_contrarian_short') && tfm_val.filter_contrarian_short
            tfm_f_val = sprintf('%s\n• **Contrarian Guard:** `ACTIVE (Short Scalp Blocked)`', tfm_f_val);
        end
        fields = [fields, struct('name', '🧠 Neural Network Validation (70/30 Hybrid)', 'value', tfm_f_val, 'inline', false)];
    end

    embed.fields = fields;

    if exist(img_file, 'file')
        [~, img_bname, img_bext] = fileparts(img_file);
        embed.image = struct('url', sprintf('attachment://%s%s', img_bname, img_bext));
    end

    footer_text = sprintf('%s OmniKNN™ Analog v2 • AI Multi-Exchange Volume Pipeline', asset_name);
    if ~isempty(status_str)
        footer_text = sprintf('%s • Status: %s', footer_text, status_str);
    end
    embed.footer = struct('text', footer_text, 'icon_url', bot_avatar_url);

    % Current UTC timestamp
    utc_time = datetime('now', 'TimeZone', 'UTC');
    embed.timestamp = datestr(utc_time, 'yyyy-mm-ddTHH:MM:SS.FFFZ');

    payload = struct();
    payload.username = bot_username;
    if ~isempty(bot_avatar_url)
        payload.avatar_url = bot_avatar_url;
    end
    payload.embeds = {embed};

    json_str = jsonencode(payload);
    fid = fopen(json_file, 'w', 'native', 'UTF-8');
    if fid ~= -1
        fwrite(fid, json_str, 'char');
        fclose(fid);
    else
        return;
    end

    if isempty(webhook_url)
        fprintf('[Discord] Webhook URL is not configured. Rich embed saved to %s.\n', json_file);
        success = true;
        return;
    end

    if exist(img_file, 'file')
        cmd = sprintf('curl.exe -s -F "files[0]=@%s" -F "payload_json=<%s" "%s"', ...
            img_file, json_file, webhook_url);
    else
        cmd = sprintf('curl.exe -s -F "payload_json=<%s" "%s"', ...
            json_file, webhook_url);
    end

    [status_code, cmd_out] = system(cmd);
    if status_code == 0 && ~contains(cmd_out, '"code":')
        fprintf('[Discord] Rich Embed signal card and forecast image posted successfully to Discord.\n');
        success = true;
    else
        fprintf('[Discord] Notice: Discord rejected rich embed payload (%s). Falling back to text.\n', cmd_out);
        success = false;
    end
end

% =========================================================================
% Text Chunks Fallback
% =========================================================================
function success = send_text_chunks(card_file, signal_file, webhook_url, bot_username, bot_avatar_url, img_file, json_file)
    success = false;
    card_text = '';

    if exist(card_file, 'file')
        try, card_text = fileread(card_file); catch, card_text = ''; end
    end
    if isempty(card_text) && exist(signal_file, 'file')
        try
            loaded = load(signal_file, 'signal');
            if isfield(loaded.signal, 'card_text')
                card_text = loaded.signal.card_text;
            end
        catch
        end
    end

    if isempty(card_text)
        fprintf('[Discord] Warning: No trade signal card text found. Skipping Discord notification.\n');
        return;
    end

    clean_text = strtrim(card_text);
    max_chunk_len = 1800;
    soft_chunk_len = 1200;

    if length(clean_text) <= max_chunk_len
        chunks = {clean_text};
    else
        lines = strsplit(clean_text, sprintf('\n'), 'CollapseDelimiters', false);
        chunks = {};
        curr_chunk = {};
        curr_len = 0;

        for i = 1:length(lines)
            line_str = lines{i};
            line_len = length(line_str) + 1;
            trimmed_line = strtrim(line_str);
            is_section_header = strncmp(trimmed_line, '====', 4);

            if ~isempty(curr_chunk) && ((curr_len + line_len > max_chunk_len) || (curr_len >= soft_chunk_len && is_section_header))
                chunks{end+1} = strjoin(curr_chunk, sprintf('\n'));
                curr_chunk = {line_str};
                curr_len = line_len;
            else
                curr_chunk{end+1} = line_str;
                curr_len = curr_len + line_len;
            end
        end
        if ~isempty(curr_chunk)
            chunks{end+1} = strjoin(curr_chunk, sprintf('\n'));
        end
    end

    num_chunks = length(chunks);
    for k = 1:num_chunks
        msg = sprintf('```text\n%s\n```', chunks{k});
        payload_struct = struct();
        payload_struct.content = msg;
        payload_struct.username = bot_username;
        if ~isempty(bot_avatar_url)
            payload_struct.avatar_url = bot_avatar_url;
        end
        json_str = jsonencode(payload_struct);

        fid = fopen(json_file, 'w', 'native', 'UTF-8');
        if fid ~= -1
            fwrite(fid, json_str, 'char');
            fclose(fid);
        else
            return;
        end

        if k == num_chunks && exist(img_file, 'file')
            cmd = sprintf('curl.exe -s -F "file=@%s" -F "payload_json=<%s" "%s"', ...
                img_file, json_file, webhook_url);
        else
            cmd = sprintf('curl.exe -s -F "payload_json=<%s" "%s"', ...
                json_file, webhook_url);
        end

        [status_code, cmd_out] = system(cmd);
        if status_code == 0
            if num_chunks > 1
                fprintf('[Discord] Part %d/%d posted successfully to Discord.\n', k, num_chunks);
            else
                fprintf('[Discord] Trade signal card and forecast image posted successfully to Discord.\n');
            end
            success = true;
        else
            fprintf('[Discord] Error posting part %d/%d to Discord: %s\n', k, num_chunks, cmd_out);
            success = false;
        end

        if num_chunks > 1 && k < num_chunks
            pause(0.5);
        end
    end
end

function out = ternary(cond, a, b)
    if cond, out = a; else, out = b; end
end

function str = format_usd(val)
    if isnan(val) || isinf(val)
        str = 'N/A';
        return;
    end
    int_part = floor(abs(val));
    dec_part = round((abs(val) - int_part) * 100);
    if dec_part == 100
        int_part = int_part + 1;
        dec_part = 0;
    end
    s = sprintf('%d', int_part);
    n = length(s);
    out = '';
    for i = 1:n
        out = [out, s(i)];
        if mod(n - i, 3) == 0 && i < n
            out = [out, ','];
        end
    end
    if val < 0
        str = sprintf('-$%s.%02d', out, dec_part);
    else
        str = sprintf('$%s.%02d', out, dec_part);
    end
end
