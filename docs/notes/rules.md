# Rule tests, 27-28 Dec 2026 (branch chat/rules)

Rules and pass conditions: `src/research/factors.py`, committed before the first run.
Data: `ancap97/NSEDATA4ME` snapshot (third party), 769 shares, Feb 2012 to 26 Oct 2026. Run: `win\factor_rules.ps1`.

**Nothing passed.** A year, after charges. NIFTY 50 with dividends: 11.73%, worst fall 38.3%.

| Rule | Within limits | All invested, 3 shares | All invested, 10 shares |
|---|---|---|---|
| low_vol | 6.4%, fall 15% | 13.3%, fall 24% | 10.3%, fall 24% |
| risk_momentum | 13.0%, fall 28% | 25.2%, fall 53% | 14.4%, fall 50% |
| mom_lowvol | 4.1%, fall 17% | 9.6%, fall 32% | 12.2%, fall 33% |

- risk_momentum within limits fails on the first half (4.7% against 12.5%); 5 of 80 trades made 94% of its profit.
- Monthly momentum (fixed earlier) also failed: about 0% a year within limits.
- Do not tune these rules. 14 more results have now been looked at on this history.

## Limits of the test
Fractional shares; share dividends not counted (NIFTY's are); cash earns nothing; 30 daily moves beyond
+80%/-45% in 2.2 million were not checked and may be unapplied corporate actions; demerger corrections that need
the local NSE store were not applied. Not run on Windows.
