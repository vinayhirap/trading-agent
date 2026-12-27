"""
TradingView bridge.

    python scripts/tv_bridge.py setup             write the alert message to paste into TradingView
    python scripts/tv_bridge.py serve             receive alerts on 127.0.0.1:8011
    python scripts/tv_bridge.py test              send one sample alert to the running receiver
    python scripts/tv_bridge.py report [--telegram]
    python scripts/tv_bridge.py lists             download NSE ASM, GSM and results dates
    python scripts/tv_bridge.py account           read Angel One holdings and funds (read only)
    python scripts/tv_bridge.py candles           5-minute candles for intraday alerts
"""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.integrations import alerts as store

PORT = 8011


def template(secret: str) -> str:
    return json.dumps({"secret": secret, "strategy": "my_strategy", "action": "buy",
                       "product": "delivery", "symbol": "{{ticker}}", "exchange": "{{exchange}}", "price": "{{close}}",
                       "stop": "REPLACE_WITH_STOP_PRICE", "tf": "{{interval}}",
                       "bar_time": "{{time}}", "sent": "{{timenow}}"}, indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["setup", "serve", "test", "report", "lists", "account", "candles"])
    ap.add_argument("--port", type=int, default=PORT)
    ap.add_argument("--telegram", action="store_true")
    a = ap.parse_args()

    if a.command == "setup":
        path = store.ensure_dir() / "alert_message.json"
        path.write_text(template(store.load_secret()))
        print(f"Open {path} and paste it into the alert's Message box.")
        print("It holds your webhook secret: do not share or screenshot it.")
    elif a.command == "serve":
        import uvicorn
        from src.integrations.tradingview import create_app
        uvicorn.run(create_app(refresh_lists=True), host="127.0.0.1", port=a.port, access_log=False)
    elif a.command == "test":
        import requests
        body = {"secret": store.load_secret(), "strategy": "bridge_test", "action": "buy",
                "symbol": "ITC", "exchange": "TEST", "price": 100, "stop": 95,
                "sent": datetime.now(timezone.utc).isoformat()}
        r = requests.post(f"http://127.0.0.1:{a.port}/tv", json=body, timeout=5)
        print(r.status_code, r.text)
        print("Telegram should show a 'DO NOT TAKE ... Only NSE shares' message.")
    elif a.command == "lists":
        from src.integrations import surveillance
        status = surveillance.refresh()
        saved = surveillance.load()
        for name, result in status.items():
            entry = saved.get(name, {})
            print(f"{name:7} {result}   {len(entry.get('items', []))} entries, dated {entry.get('day', 'never')}")
    elif a.command in ("account", "candles"):
        from src.integrations import angel_account, intraday
        try:
            if a.command == "account":
                acc = angel_account.sync()
                print(f"Cash Rs {acc['cash']:,.0f}, {len(acc['holdings'])} holdings, "
                      f"{acc['open_positions']} open positions. See the TradingView test page.")
            else:
                print(intraday.fetch_missing(store.read_alerts()))
        except angel_account.AccountError as e:
            sys.exit(str(e))
    else:
        from src.integrations.forward import limits_from_settings, report
        rows = [r for r in store.read_alerts() if r["strategy"] != "bridge_test"]
        if rows:
            from src.integrations import benchmark
            try:
                benchmark.refresh()
            except (Exception, SystemExit) as e:
                print(f"NIFTY 50 history not refreshed ({type(e).__name__}).")
        text = report(rows, limits_from_settings())
        print(text)
        if a.telegram:
            import html
            from src.alerts.telegram_sender import TelegramSender
            sent = TelegramSender().send_message(html.escape(text[:3500]))
            print("Sent to Telegram." if sent else "Telegram message not sent.")


if __name__ == "__main__":
    main()
