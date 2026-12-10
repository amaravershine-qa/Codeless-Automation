"""
Local UI server for the AI automation tool.

    python server.py      ->  http://127.0.0.1:8000

Create test cases from plain-English prompts, then press Run to execute them
in a visible (headed) Chromium window.
"""
import asyncio
import base64
import binascii
import ipaddress
import json
import re
import secrets
import shutil
import sys
import threading
import uuid
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from openai import AsyncOpenAI, AuthenticationError
from playwright.async_api import async_playwright

import settings

from ai_automation import ARTIFACTS, Agent, normalize_url

BASE = Path(__file__).resolve().parent
DB = BASE / "tests.json"
SUITES_DB = BASE / "suites.json"
app = FastAPI()


def _build() -> str:
    files = ("server.py", "ai_automation.py", "settings.py", "index.html")
    return str(int(max((BASE / f).stat().st_mtime for f in files)))


STARTED_BUILD = _build()  # which version of the code this process loaded


@app.get("/api/version")
def version():
    return {"build": STARTED_BUILD}


@app.middleware("http")
async def guard(request: Request, call_next):
    """Restrict hosts, require Basic auth off-device, and never cache the UI."""
    allowed = settings.allowed_hosts()
    if request.headers.get("host", "") not in allowed:  # blocks DNS-rebinding
        return JSONResponse({"detail": "Forbidden host"}, status_code=403)
    client_host = request.client.host if request.client else ""
    try:
        remote = not ipaddress.ip_address(client_host).is_loopback
    except ValueError:
        remote = True
    if remote:
        auth = request.headers.get("authorization", "").split(" ", 1)
        valid = False
        if len(auth) == 2 and auth[0].lower() == "basic":
            try:
                credentials = base64.b64decode(auth[1], validate=True).decode("utf-8")
                username, separator, password = credentials.partition(":")
                valid = (bool(separator) and secrets.compare_digest(username, "automation")
                         and secrets.compare_digest(password.encode(), settings.access_password().encode()))
            except (binascii.Error, UnicodeDecodeError, ValueError):
                pass
        if not valid:
            return JSONResponse({"detail": "Authentication required"}, status_code=401,
                                headers={"WWW-Authenticate": 'Basic realm="AI Test Automation"'})
    origin = request.headers.get("origin")
    if origin and request.method not in ("GET", "HEAD") and origin.split("://", 1)[-1] not in allowed:
        return JSONResponse({"detail": "Forbidden origin"}, status_code=403)  # blocks other websites
    resp = await call_next(request)
    resp.headers["Cache-Control"] = "no-store"
    return resp
runs: dict[str, dict] = {}
run_lock = threading.Lock()


def load() -> list[dict]:
    return json.loads(DB.read_text()) if DB.exists() else []


def save(tests: list[dict]) -> None:
    DB.write_text(json.dumps(tests, indent=2))


def load_suites() -> list[dict]:
    return json.loads(SUITES_DB.read_text()) if SUITES_DB.exists() else []


def save_suites(suites: list[dict]) -> None:
    SUITES_DB.write_text(json.dumps(suites, indent=2))


class TestIn(BaseModel):
    name: str = ""
    url: str = ""
    prompts: str


class TestUpdate(BaseModel):
    name: str = ""
    prompts: str


class SuiteIn(BaseModel):
    name: str = ""
    test_ids: list[str]


def parse_prompts(text: str) -> list[str]:
    steps = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(\d+[.)]|[-*])\s*", "", line).strip()  # strip "1." / "-" prefixes
        if line and not line.startswith("#"):
            steps.append(line)
    return steps


# ---------------------------------------------------------------- test cases
@app.get("/api/tests")
def list_tests():
    return load()


@app.post("/api/tests")
def create_test(body: TestIn):
    steps = parse_prompts(body.prompts)
    if not steps:
        raise HTTPException(400, "Please enter at least one prompt.")
    url = ""
    if body.url.strip():
        try:
            url = normalize_url(body.url)  # "example.com" -> "https://example.com"
        except ValueError as ex:
            raise HTTPException(400, f"Start URL: {ex}")
    tests = load()
    test = {
        "id": uuid.uuid4().hex[:8],
        "name": body.name.strip() or f"Test case {len(tests) + 1}",
        "url": url,
        "steps": steps,
    }
    tests.append(test)
    save(tests)
    return test


@app.delete("/api/tests/{tid}")
def delete_test(tid: str):
    save([t for t in load() if t["id"] != tid])
    suites = load_suites()
    if suites:
        for suite in suites:
            suite["test_ids"] = [test_id for test_id in suite["test_ids"] if test_id != tid]
        save_suites(suites)
    return {"ok": True}


@app.put("/api/tests/{tid}")
def update_test(tid: str, body: TestUpdate):
    tests = load()
    test = next((item for item in tests if item["id"] == tid), None)
    if not test:
        raise HTTPException(404, "Test case not found")
    if any(run["test_id"] == tid and run["status"] == "running" for run in runs.values()):
        raise HTTPException(409, "Cannot edit a test case while it is running")
    steps = parse_prompts(body.prompts)
    if not steps:
        raise HTTPException(400, "A test case must have at least one step.")
    test["name"] = body.name.strip() or test["name"]
    test["steps"] = steps
    save(tests)
    return test


@app.get("/api/suites")
def list_suites():
    return load_suites()


@app.post("/api/suites")
def create_suite(body: SuiteIn):
    test_ids = list(dict.fromkeys(body.test_ids))
    if not test_ids:
        raise HTTPException(400, "Select at least one test case for the regression suite.")
    existing = {test["id"] for test in load()}
    missing = [test_id for test_id in test_ids if test_id not in existing]
    if missing:
        raise HTTPException(400, f"Unknown test case IDs: {', '.join(missing)}")
    suites = load_suites()
    suite = {
        "id": uuid.uuid4().hex[:8],
        "name": body.name.strip() or f"Regression suite {len(suites) + 1}",
        "test_ids": test_ids,
    }
    suites.append(suite)
    save_suites(suites)
    return suite


# ------------------------------------------------------------------ settings
class SettingsIn(BaseModel):
    api_key: str | None = None
    model: str | None = None


def settings_view(warning=None) -> dict:
    k = settings.api_key()
    return {"api_key_set": bool(k), "api_key_hint": (k[:3] + "…" + k[-4:]) if len(k) > 8 else "",
            "model": settings.model(), "warning": warning}


@app.get("/api/settings")
def get_settings():
    return settings_view()  # the key itself is never sent to the browser


@app.post("/api/settings")
async def post_settings(body: SettingsIn):
    warning, key = None, (body.api_key or "").strip()
    if key:
        try:
            async with AsyncOpenAI(api_key=key) as c:
                await c.models.list()
        except AuthenticationError:
            raise HTTPException(400, "OpenAI rejected this API key.")
        except Exception as ex:  # noqa: BLE001  (offline etc.: still save)
            warning = f"Saved, but the key could not be verified right now ({type(ex).__name__})."
    settings.save(api_key=key or None, model=(body.model or "").strip() or None)
    return settings_view(warning)


# ---------------------------------------------------------------------- runs
async def execute(rid: str, test: dict) -> None:
    run = runs[rid]
    failed = False
    try:
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=False, slow_mo=250)  # visible browser
            page = await browser.new_page(viewport={"width": 1280, "height": 800})
            agent = Agent(page, interactive=False, start_url=test.get("url"),
                          popup_prompts=test["steps"])
            if test.get("url"):
                await page.goto(test["url"])
            for i, prompt in enumerate(test["steps"]):
                if failed:
                    run["steps"][i]["status"] = "skipped"
                    continue
                run["steps"][i]["status"] = "running"
                r = await agent.run(prompt)
                shot = None
                if r.screenshot and Path(r.screenshot).exists():
                    dest = ARTIFACTS / f"{rid}_{i + 1}.png"
                    shutil.move(r.screenshot, dest)
                    shot = f"/artifacts/{dest.name}"
                run["steps"][i].update(
                    status="passed" if r.ok else "failed", message=r.message, screenshot=shot)
                failed = not r.ok
            run["status"] = "failed" if failed else "passed"
            try:
                await asyncio.sleep(3)  # let the user see the final state
                await browser.close()
            except Exception:  # noqa: BLE001  (user may have closed the window)
                pass
    except Exception as ex:  # noqa: BLE001
        run["status"] = "error"
        run["error"] = f"{type(ex).__name__}: {ex}"


def start_runs(test_cases: list[dict]) -> dict[str, str]:
    with run_lock:
        active = {run["test_id"] for run in runs.values() if run["status"] == "running"}
        conflicts = [test["name"] for test in test_cases if test["id"] in active]
        if conflicts:
            raise HTTPException(409, f"Already running: {', '.join(conflicts)}")

        run_ids = {}
        workers = []
        for test in test_cases:
            rid = uuid.uuid4().hex[:8]
            run_ids[test["id"]] = rid
            runs[rid] = {
                "test_id": test["id"], "status": "running", "error": None,
                "steps": [{"status": "pending", "message": "", "screenshot": None}
                          for _ in test["steps"]],
            }
            workers.append(threading.Thread(
                target=lambda run_id=rid, case=test: asyncio.run(execute(run_id, case)),
                daemon=True))
    for worker in workers:
        worker.start()
    return run_ids


@app.post("/api/tests/{tid}/run")
def run_test(tid: str):
    test = next((t for t in load() if t["id"] == tid), None)
    if not test:
        raise HTTPException(404, "Test case not found")
    if not settings.api_key():
        raise HTTPException(400, "Add your OpenAI API key in Settings first.")
    return {"run_id": start_runs([test])[tid]}


@app.post("/api/suites/{sid}/run")
def run_suite(sid: str):
    suite = next((item for item in load_suites() if item["id"] == sid), None)
    if not suite:
        raise HTTPException(404, "Regression suite not found")
    if not settings.api_key():
        raise HTTPException(400, "Add your OpenAI API key in Settings first.")
    tests = {test["id"]: test for test in load()}
    missing = [test_id for test_id in suite["test_ids"] if test_id not in tests]
    if missing:
        raise HTTPException(409, "Suite contains test cases that no longer exist.")
    test_cases = [tests[test_id] for test_id in suite["test_ids"]]
    return {"runs": start_runs(test_cases)}


@app.get("/api/runs/{rid}")
def get_run(rid: str):
    if rid not in runs:
        raise HTTPException(404, "Run not found")
    return runs[rid]


app.mount("/artifacts", StaticFiles(directory=ARTIFACTS), name="artifacts")


@app.get("/")
def index():
    return FileResponse(BASE / "index.html")

if __name__ == "__main__":
    if not sys.stdout or not sys.stdout.isatty():  # background mode: log to a file
        settings.HOME.mkdir(parents=True, exist_ok=True)
        sys.stdout = sys.stderr = open(settings.HOME / "server.log", "a", buffering=1, encoding="utf-8")
    print(f"AI Test Automation running at {settings.access_url()}")
    cert, key = settings.tls_files()
    uvicorn.run(app, host=settings.bind_host(), port=settings.port(), log_level="warning",
                ssl_certfile=cert, ssl_keyfile=key)
