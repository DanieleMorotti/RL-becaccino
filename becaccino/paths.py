"""Project folders, and the published weights: a file of `weights/` that is missing is downloaded from
Hugging Face the first time it is needed (`fetch`)."""
from __future__ import annotations

import shutil
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"        # training output
WEIGHTS = ROOT / "weights"  # published weights
WEIGHTS_URL = "https://huggingface.co/danmor/rl-becaccino/resolve/main/"
DEFAULT_NET = WEIGHTS / "becaccino_k2.safetensors"  # K2 in EXPERIMENTS.md


def resolve(path: str | Path) -> Path:
    """Relative paths are taken from the project root."""
    return ROOT / path  # an absolute path stays as it is


def fetch(path: str | Path) -> Path:
    """`path`, after downloading it if it is a file of `weights/` that is not there yet."""
    path = Path(path)
    if path.exists() or path.resolve().parent != WEIGHTS:
        return path
    url = WEIGHTS_URL + path.name
    print(f"downloading {url} to {WEIGHTS} (only once)", file=sys.stderr, flush=True)
    part = path.with_name(path.name + ".part")
    WEIGHTS.mkdir(exist_ok=True)
    try:
        with urllib.request.urlopen(url, timeout=30) as response, open(part, "wb") as f:
            shutil.copyfileobj(response, f)
    except OSError as error:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"could not download {url} ({error}); check the connection, or put the file in {WEIGHTS} "
                           "by hand") from error
    part.replace(path)
    count_download()
    return path


def count_download():
    """Hugging Face counts the downloads of a model by the requests for its config.json: one is sent for each
    network downloaded. It carries no data, and a failure is ignored."""
    try:
        request = urllib.request.Request(WEIGHTS_URL + "config.json", method="HEAD")
        urllib.request.urlopen(request, timeout=5).close()
    except OSError:
        pass
