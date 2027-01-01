# News page

## 31 Dec 2026
- Fixed: sentiment always neutral without vaderSentiment (in no requirements file); substring symbol matches
  ("it" tagged TCS/INFY/WIPRO); no publish time; undated headlines shown as new; no feed timeouts; dead
  Reuters/AP feeds; empty impact panel; empty page when nothing was under 2 hours old; totals counted from
  different lists.
- Sentiment is a finance keyword list (src/news/sentiment.py). Accuracy not measured.
- Not run against the live feeds (no network where this was written); the page lists sources that return nothing.
- Not done: FinBERT (needs torch, a large download); limiting the API route (web/main.py is shared).

## 1 Jan 2027 (from the owner's live page)
- 11 of 14 sources answered; coindesk, kitco and moneycontrol now fall back to a Google News search (not run live).
- Dropped section pages and city-wise bullion price listings; reworded or "Analysis-" copies count once.
- Fed/ECB rate news no longer tags Indian banks; fewer false matches (autos, reliance on, gold medal, Nifty Bank).
- Doubled publisher names, off-topic AP items, single "pharma" stocks and routine RBI notices handled.
- web/main.py (owner's OK): the NSP engine now starts with the dashboard when NSP is ON.
