# Session notes: web pages

Branch `chat/web-pages`. 26 Dec 2026. Linux, Python 3.12, pages run in jsdom with no live feed.

## Fixed
| Severity | Page | Flaw |
|---|---|---|
| High | Events, Alerts (and any page showing feed text) | Outside text ran as HTML; now sanitised in `web/safety.py` |
| High | Trade | Any symbol at any price; now NSE equities, within 2% of the last price when one exists |
| Medium | AI | Sent chat and portfolio context to an outside API with no key; now local answers only |
| Medium | Status | Unchecked services and models shown as healthy |
| Medium | Trade | "RL size" used an invented 55% win rate; replaced by risk-limit sizing |
| Low | Alerts, FII/DII, tuning, System Health | Bad input accepted; phases marked complete regardless of files |

## Open
- Medium: with no stored price (feed down), a paper order is accepted at the typed price.
- Medium: Crude contract details and Events dates are unverified.
- Medium: Charts, Options OI, Regime, NSP need review with live data.
- Low: `/api/rl-sizer` is no longer used by a page; `DASHBOARD_API_KEY` breaks page requests.

## Shared files touched
`web/main.py` (owner asked for page fixes), `tests/test_safety.py`, `tests/test_fixes.py`.
