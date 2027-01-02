import json, shutil, subprocess
from pathlib import Path

import pytest

JS = Path(__file__).parents[1] / "web/static/js/flow.js"


@pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")
def test_width_follows_amount_and_outflow_is_marked():
    code = f"const f=require({json.dumps(str(JS))}).flowScale;console.log(JSON.stringify([f(100,400),f(-400,400),f(0,0)]))"
    small, big, none = json.loads(subprocess.check_output(["node", "-e", code]))
    assert (small["width"], big["width"], none["width"]) == (21.5, 40, 0)
    assert big["out"] and not small["out"] and big["seconds"] < small["seconds"]
