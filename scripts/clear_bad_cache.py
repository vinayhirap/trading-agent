"""
Set aside cached candles that the old symbol lookup filled with another instrument.

    python scripts/clear_bad_cache.py

Files are renamed to *.parquet.bad (not deleted) and downloaded again when next needed.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.settings import settings  # noqa: E402
from src.data.adapters.yfinance_adapter import YFinanceAdapter  # noqa: E402
from src.data.models import ALL_SYMBOLS  # noqa: E402


def old_lookup(symbol: str) -> str:
    """The faulty rule, kept only to find the files it spoiled."""
    text = symbol.strip().upper()
    if text in ALL_SYMBOLS:
        return ALL_SYMBOLS[text].symbol

    def normal(name: str) -> str:
        name = name.upper().strip().replace(".NS", "")
        for old, new in ((".LTD", " LTD"), (".LIMITED", " LIMITED"), (".CORP", " CORP"),
                         ("&", " AND "), ("..", "."), ("-", " "), ("/", " "), ("  ", " ")):
            name = name.replace(old, new)
        return name.strip()

    wanted = normal(text)
    for info in ALL_SYMBOLS.values():
        company = normal(info.name)
        if wanted in company or company in wanted:
            return info.symbol
    return symbol


def clear(base: Path) -> list[Path]:
    resolve = YFinanceAdapter.__new__(YFinanceAdapter)._resolve_symbol
    moved = []
    for path in sorted(Path(base).rglob("*.parquet")):
        symbol = path.stem.rsplit("_", 1)[0].replace("IDX_", "^").replace("_", ".")
        if old_lookup(symbol) != resolve(symbol):
            path.replace(path.with_name(path.name + ".bad"))
            moved.append(path)
    return moved


if __name__ == "__main__":
    found = clear(settings.PROCESSED_DATA_DIR)
    for path in found:
        print("set aside:", path.name)
    print(f"{len(found)} wrongly filled cache file(s) set aside.")
