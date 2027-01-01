"""Keyword sentiment for market headlines. No extra package needed.

General-purpose word lists (VADER) read finance badly, so this one is finance-only,
in the spirit of the Loughran-McDonald dictionary. It counts words; it does not
understand a sentence. Its accuracy has not been measured.
"""
import math
import re

# phrases are matched first and removed, so "rate cut" is not read as "cut"
PHRASES = {
    "rate cut": 2, "rate hike": -2, "beats estimates": 2, "misses estimates": -2, "record high": 2,
    "record low": -2, "all-time high": 2, "profit warning": -2.5, "guidance cut": -2, "raises guidance": 2,
    "fii buying": 2, "fii selling": -2, "output cut": 1.5, "supply cut": 1.5, "inventory draw": 1,
    "inventory build": -1, "trade war": -2, "sell-off": -2, "selloff": -2, "52-week high": 1.5,
    "52-week low": -1.5, "sharply up": 1.5, "sharply down": -1.5, "new peak": 1.5, "best-ever": 1.5,
    "life-time high": 1.5,
}
WORDS = {
    **dict.fromkeys("surge surges surged soar soars soared jump jumps jumped rally rallies rallied "
                    "zooms zoomed skyrockets surging jumping rallying spurt spurts".split(), 2),
    **dict.fromkeys("gain gains gained rise rises rose climb climbs climbed advance advances rebound rebounds "
                    "recovers recovery upgrade upgrades upgraded outperform profit growth strong beats bullish "
                    "approval approved boosts buyback dividend gainer rising gaining climbing".split(), 1),
    **dict.fromkeys("crash crashes crashed plunge plunges plunged tumble tumbles tumbled slump slumps slumped "
                    "sinks sank collapse collapses fraud default defaults bankruptcy plunging tanks tanked".split(), -2),
    **dict.fromkeys("fall falls fell drop drops dropped decline declines declined slide slides slid loss losses "
                    "downgrade downgrades downgraded weak misses bearish probe penalty lawsuit ban bans "
                    "warning warns fears inflation recession layoffs sanctions stalls stalled weigh weighs weakest worst drag drags beating falling dropping declining sliding".split(), -1),
}
NEGATORS = {"no", "not", "never", "without", "fails", "denies"}


def score(text: str) -> tuple[float, str]:
    """(-1..1, BULLISH | BEARISH | NEUTRAL)"""
    t = (text or "").lower()
    total = 0.0
    for phrase, value in PHRASES.items():
        t, n = re.subn(rf"\b{re.escape(phrase)}s?\b", " ", t)
        total += value * n
    words = re.findall(r"[a-z]+", t)
    for i, word in enumerate(words):
        value = WORDS.get(word, 0)
        if value and NEGATORS.intersection(words[max(0, i - 2):i]):
            value = -value / 2
        total += value
    compound = round(total / math.sqrt(total * total + 4), 3)
    return compound, "BULLISH" if compound > 0.2 else "BEARISH" if compound < -0.2 else "NEUTRAL"
