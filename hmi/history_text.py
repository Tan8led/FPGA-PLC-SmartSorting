"""Read pre-English shift labels without rewriting archived databases."""
import json
import re
from pathlib import Path

_legacy = json.loads(Path(__file__).with_name("history_en.json").read_text("ascii"))
_words = re.compile(r"[\u3400-\u9fff]+")


def english(value):
    if not isinstance(value, str) or not _words.search(value):
        return value
    return _words.sub(lambda m: _legacy.get(m[0], "Legacy event"), value).replace("\uff0c", ", ").replace("\u3001", ", ").replace("\u3000", " ")
