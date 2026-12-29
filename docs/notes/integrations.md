# Integrations notes

Branch `chat/integrations`, rebased onto `origin/main` at 3565149. 26 Dec 2026. Linux, Python 3.12.

## TradingView bridge
Alert -> size, charges and warnings on Telegram -> forward test on your capital. No orders.
Uses the same risk gate and entry blocks (`src/risk/protections.py`) as paper trades. This is
change list item 10, which `docs/notes/robust.md` lists as not done.

    .\win\tv_bridge.ps1 setup     writes data\integrations\alert_message.json
    .\win\tv_bridge.ps1 serve     receiver on 127.0.0.1:8011 (leave running)
    .\win\tv_bridge.ps1 test      sample alert, second window
    .\win\tv_bridge.ps1 report    add --telegram to send it

Needs `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in `.env`, and the NSE store (`win\nse_sync.ps1`).

### Public address
TradingView needs HTTPS on port 443. With Tailscale installed and signed in (Funnel is in beta):

    tailscale funnel --bg 8011          # prints https://<pc>.<tailnet>.ts.net
    tailscale funnel reset              # turn it off

Webhook URL in the alert: that address plus `/tv`. Funnel **only** 8011, never 8010 (the dashboard).
TradingView also needs 2FA. Optional: `$env:TV_IP_CHECK="1"` accepts only TradingView's addresses
(turn on after one real alert has arrived; the forwarded address was not tested through Funnel).

### Alert message
Paste `alert_message.json`, set `strategy`, and put a number in `stop` (`action` = `exit` needs none).
For a stop that changes per signal, in your own Pine script (not compiled here):

    secret = input.string("", "Webhook secret")
    send(action, stop) =>
        msg = '{"secret":"' + secret + '","strategy":"nsp","action":"' + action +
             '","symbol":"' + syminfo.ticker + '","exchange":"' + syminfo.prefix +
             '","price":"' + str.tostring(close) + '","stop":"' + str.tostring(stop) +
             '","bar_time":"' + str.tostring(time) +
             '","sent":"' + str.format_time(timenow, "yyyy-MM-dd'T'HH:mm:ssZ", "UTC") + '"}'
        alert(msg, alert.freq_once_per_bar_close)

Then create the alert with condition "Any alert() function call". Never publish a script with the secret in it.

## Added 27 Dec 2026
- NSE ASM and GSM lists refuse an alert; results due within 10 days warn. `serve` refreshes every 6 hours, or
  `.\win\tv_bridge.ps1 lists`. If NSE refuses, save its CSVs in `data\integrations\nse_manual\` as
  `asm*.csv`, `gsm*.csv`, `events*.csv`. A list that is missing or over 3 days old shows NOT CHECKED.
- `account`: Angel One holdings, cash and open positions. Read calls only.
- Dashboard page `/bridge` (TradingView test).
- Intraday: set `"product": "intraday"` in the buy and exit messages, then `candles` after 15:45 on that day
  or later, then `report`. 5-minute candles, square off at 15:15, intraday charges, no leverage.

Shared files touched with the owner's approval: `web/main.py`, `web/templates/base.html`.

## Open
| Severity | Flaw |
|---|---|
| High | Alerts sent while the PC or bridge is off are lost |
| High | The NSE feeds are unofficial and were not reached from the build machine; their field names are from third-party sources |
| Medium | NIFTY 50 comparison adds dividends from the published or an assumed yield, and counts idle cash as earning nothing |
| Medium | Daily test ignores dividends; a stop on the entry day is assumed to work |
| Medium | Intraday results assume 5-minute bars fill as described; spread and queue are only the 0.05% slippage |
| Medium | The secret travels in the alert body. It can only add alerts |
| Medium | Limits are per strategy and product, separate from each other and from the dashboard's paper account |
| Low | Surveillance ESM and BSE lists are not read |

## Verified on the owner's PC (27 Dec 2026)
347 tests passed, 6 skipped. `test` alert reached Telegram. `lists`: ASM 157, GSM 76, results 52.
The Cloudflare quick tunnel connected (its address changes on every start).

## Removed
`extensions/tradingview-watcher`: it posted to port 8502 and no route received it. Recoverable from git.
`docs/PROJECT_OVERVIEW.md` (shared) still lists it.

## Not tested
A real TradingView alert, Angel One holdings, funds and candles, the NIFTY 50 download, the dashboard page
in a real browser on the owner's PC, the Pine snippet. Add `","product":"intraday` to the Pine message
for intraday use.
\n## 29 Dec 2026\n- TradingView bridge messages now obey the Signal Alerts switch. `report --telegram` still sends.\n