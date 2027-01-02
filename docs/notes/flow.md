# FLOW terminal queue (owner brief, 2 Jan 2027)
Done: animated FII/DII flowchart at the top of /fii-dii (latest day, 5D, 20D, MTD, YTD; pause; table; source and date).

Queued, in order:
1. /flow page and FLOW command (needs a route in web/main.py: owner approval).
2. FII vs DII bars 10/20/60, streaks, z-score; cumulative flow vs NIFTY (extend fii_dii.html, do not duplicate).
3. Participant-wise OI: parser, fixtures, table participant_oi, long/short ratio, PCR, max pain.
4. Bulk/block deals and insider trades: parsers, fixtures, tables.
5. Node drill-down, hover tooltips, phone layout.
6. Sector flow (labelled proxy only) and right-hand sector nodes.
7. HDS-lite holder panel (shareholding, MF holdings).
8. DES/FA/CN command routing, unknown-command message.
9. DII split (MF, insurance) and MF SIP node: only once a real source is ingested. Retail: omit without one.
No directional or buy/sell labels. Never fill a failed fetch.
