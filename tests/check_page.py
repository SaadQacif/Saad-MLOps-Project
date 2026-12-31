"""Open the written page in Chrome and compare its answers with those of the service.

python -m potato_leaf.page && python tests/check_page.py site
"""

import json
import subprocess
import sys
import tempfile
from dataclasses import asdict
from pathlib import Path

from potato_leaf.config import ROOT
from potato_leaf.predict import Predictor, open_photo

site = Path(sys.argv[1])
picture = sys.argv[2] if len(sys.argv) > 2 else "page.png"
files = [e["file"] for e in json.loads((site / "model.json").read_text())["examples"]]
answers = Predictor()([open_photo(site / file) for file in files])
with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
    json.dump(dict(zip(files, map(asdict, answers), strict=True)), f)
    f.flush()
    raise SystemExit(subprocess.run(["node", ROOT / "web/browser.mjs", site, f.name, picture]).returncode)
