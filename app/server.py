"""L7a: local viewer server. Loopback only, read only, no keys.

usage: app/app.sh start        serves http://127.0.0.1:8042
There is deliberately no route that starts a simulation: the app must not be able to spend a run or a token."""
import os
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from fastapi import FastAPI, HTTPException                            # noqa: E402
from fastapi.middleware.gzip import GZipMiddleware                    # noqa: E402
from fastapi.responses import FileResponse, PlainTextResponse         # noqa: E402
from fastapi.staticfiles import StaticFiles                           # noqa: E402
from starlette.middleware.trustedhost import TrustedHostMiddleware    # noqa: E402

from heatvol import webexport                                         # noqa: E402

HOST, PORT = "127.0.0.1", int(os.environ.get("HEATVOL_PORT", 8042))   # the variable is for tests; the app lives on 8042
STATIC = HERE / "static"
DATA = re.compile(r"index\.json|[a-z0-9_-]{1,40}/(buildings\.json|[0-9]{1,3}/((meta|lines|floors)\.json|(speed|w|T)\.f32))")
CSP = "default-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'"


class Static(StaticFiles):
    async def check_config(self):                                    # a missing folder is a 404, not a crash
        pass


app = FastAPI(title="heatvol", docs_url=None, redoc_url=None, openapi_url=None)       # the docs page would load from a CDN
app.add_middleware(GZipMiddleware, minimum_size=2048, compresslevel=5)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])    # stops DNS rebinding


@app.middleware("http")
async def headers(request, call_next):
    r = await call_next(request)
    r.headers.update({"Content-Security-Policy": CSP, "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})
    return r


@app.get("/health")
def health():
    return {"ok": True}


@app.get("/api/status")
def status():
    """State of every exported case. Hashes all inputs, so do not poll it."""
    cases = {}
    for c, s in webexport.exported().items():
        old, gone = webexport.stale(c, s), webexport.missing(c, s["entry"])
        cases[c] = {**s["entry"], "stale": bool(old), "stale_why": old, "missing": gone,
                    "built_utc": s["built_utc"], "heat": s["heat"], "notes": s["notes"]}
    return {"app": "heatvol", "ok": bool(cases) and not any(c["stale"] or c["missing"] for c in cases.values()),
            "viewer": (STATIC / "index.html").is_file(), "cases": cases, "not_exported": [c for c in webexport.sites() if c not in cases]}


@app.get("/data/{path:path}")
def data(path: str):
    web = webexport.web().resolve()
    p = (web / path).resolve()
    if not (DATA.fullmatch(path) and p.is_relative_to(web) and p.is_file()):
        raise HTTPException(404)
    return FileResponse(p, media_type="application/json" if p.suffix == ".json" else "application/octet-stream")


@app.get("/")
def index():
    page = STATIC / "index.html"
    return FileResponse(page) if page.is_file() else PlainTextResponse("app/static/index.html is missing (lane L7b)", 503)


app.mount("/", Static(directory=STATIC, check_dir=False))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
