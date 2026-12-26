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

## Open
| Severity | Flaw |
|---|---|
| High | Alerts sent while the PC or bridge is off are lost, so the record can be incomplete |
| High | Forward test uses daily bars: intraday strategies are not scored |
| Medium | Not compared with NIFTY 50, so it can never say a strategy passed |
| Medium | Dividends are ignored; a stop on the entry day is assumed to work |
| Medium | The secret travels in the alert body (TradingView cannot add headers). It can only add alerts |
| Medium | Position limits are per strategy, and separate from the dashboard's paper account |
| Low | `extensions/tradingview-watcher` posts to port 8502, which nothing in the app serves |

## Not tested
A real TradingView alert, Tailscale Funnel, Telegram delivery, the real NSE store, Windows, the `.ps1`
file, the Pine snippet.

## Next (needs owner approval where shared)
1. Dashboard page for the forward test (`web/main.py`).
2. Angel One read-only holdings and funds (today only Groww syncs).
3. NSE results dates and surveillance (ASM/GSM) lists as trade-check warnings.
4. Intraday scoring with Angel One candles.
