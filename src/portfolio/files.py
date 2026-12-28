"""Save JSON so that a crash part-way never leaves half a file."""
import json
import os
from pathlib import Path


def write_json(path: Path, data, indent: int | None = None) -> None:
    scratch = path.parent / "cache"            # data/cache/ is ignored by git, a .tmp beside the file is not
    scratch.mkdir(parents=True, exist_ok=True)
    temp = scratch / (path.name + ".tmp")
    temp.write_text(json.dumps(data, indent=indent), encoding="utf-8")
    os.replace(temp, path)
