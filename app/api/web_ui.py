"""Serve the web UI (web/) at /ui, and redirect / there.
"""


import re

from fastapi import APIRouter, FastAPI
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from app.config import WEB_DIR

router = APIRouter(include_in_schema=False)
_ASSET_LINK = re.compile(r'(href|src)="((?:css|js)/[^"?]+)"')


@router.get("/ui/")
@router.get("/ui/index.html")
def ui_index():
    """index.html with its css/ and js/ links stamped with each file's modification
    time, so a browser always fetches the current files after an update instead
    of mixing a new page with old cached scripts."""
    html = (WEB_DIR / "index.html").read_text(encoding="utf-8")

    def stamp(m: re.Match) -> str:
        version = int((WEB_DIR / m.group(2)).stat().st_mtime)
        return f'{m.group(1)}="{m.group(2)}?v={version}"'

    return HTMLResponse(_ASSET_LINK.sub(stamp, html), headers={"Cache-Control": "no-cache"})


@router.get("/")
def root():
    return RedirectResponse(url="/ui/")


def mount_web_ui(app: FastAPI) -> None:
    """The /ui/ routes above must be registered before this mount."""
    app.mount("/ui", StaticFiles(directory=WEB_DIR, html=True), name="ui")
