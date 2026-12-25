# verify_fixes.py — run from your project root: python verify_fixes.py

ok = True

checks = [
    ('src/analysis/realtime_advisor.py',  'def _get_live_candles',         'Fix 1: _get_live_candles method exists'),
    ('src/streaming/price_store.py',      'AssetClass.FUTURES',            'Fix 2a: MCX futures excluded from yf.download'),
    ('src/streaming/price_store.py',      'AssetClass.CRYPTO',             'Fix 2b: Crypto excluded from yf.download'),
    ('web/main.py',                       'start_in_thread',               'Fix 3: EventBus uses start_in_thread()'),
    ('web/templates/charts.html',         'tradingview-widget',            'Fix 4: charts.html has TradingView widget'),
    ('src/analysis/options_oi.py',        'expected outside market hours', 'Fix 5: Options OI 404 downgraded to DEBUG'),
    ('src/streaming/mcx_token_manager.py','_fallback_warned',              'Fix 6: ALUMINIUM warn-once set'),
]

for path, needle, label in checks:
    try:
        found = needle in open(path, encoding='utf-8').read()
        print(f"{'✅' if found else '❌'} {label}")
        if not found:
            ok = False
    except FileNotFoundError:
        print(f"❌ {label}  (file not found: {path})")
        ok = False

print()
print("All fixes verified ✅" if ok else "❌ Some fixes missing — re-copy the files and retry")