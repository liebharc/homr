"""
Verovio writes dynamics next to a text, metronome notes and the accidentals of chord symbols as
text in its music fonts. It embeds them as WOFF2, which rsvg-convert ignores: without the fonts it
draws boxes with the character codes.
"""

import base64
import os
import re
from functools import cache
from io import BytesIO
from pathlib import Path

from homr.simple_logging import eprint

FONTS = ["Leipzig", "Bravura", "Gootville", "Leland", "Petaluma"]
_FOLDER = Path(__file__).parent.parent.parent.absolute() / "datasets" / "verovio_fonts"
_SYSTEM_CONFIG = "/etc/fonts/fonts.conf"


def _write(file: Path, content: bytes) -> None:
    """Other processes may write or read the same file."""
    if not file.exists() or file.read_bytes() != content:
        temporary = file.with_name(f".{file.name}.{os.getpid()}")
        temporary.write_bytes(content)
        temporary.replace(file)


def _to_ttf(css: str) -> bytes:
    from fontTools.ttLib import (  # noqa: PLC0415 - only the dataset conversion needs it
        TTFont,
    )

    data = re.search(r"base64,([A-Za-z0-9+/=]+)", css)
    if data is None:
        raise ValueError("Unexpected Verovio font")
    font = TTFont(BytesIO(base64.b64decode(data[1])), recalcTimestamp=False)
    font.flavor = None
    result = BytesIO()
    font.save(result)
    return result.getvalue()


@cache
def install_music_fonts() -> None:
    """
    Makes the music fonts available to this process and the ones it starts. Must be called
    before the process draws its first text.
    """
    import verovio  # noqa: PLC0415 - only the dataset conversion needs it

    system_config = os.environ.get("FONTCONFIG_FILE", _SYSTEM_CONFIG)
    config = _FOLDER / "fonts.conf"
    if system_config == str(config):
        return  # a parent process did it
    if not Path(system_config).exists():
        eprint("WARNING: No fontconfig, dynamics with text are drawn as boxes")
        return
    _FOLDER.mkdir(parents=True, exist_ok=True)
    data = Path(verovio.__file__).parent / "data"
    for font in FONTS:
        _write(_FOLDER / f"{font}.ttf", _to_ttf((data / f"{font}.css").read_text()))
    _write(
        config,
        f"""<?xml version="1.0"?>
<!DOCTYPE fontconfig SYSTEM "fonts.dtd">
<fontconfig>
  <include>{system_config}</include>
  <dir>{_FOLDER}</dir>
  <cachedir>{_FOLDER / "cache"}</cachedir>
</fontconfig>
""".encode(),
    )
    os.environ["FONTCONFIG_FILE"] = str(config)
