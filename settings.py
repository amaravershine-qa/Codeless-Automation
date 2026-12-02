"""Persistent settings stored in ~/.ai_automation/config.json (readable only by you)."""
import json
import ipaddress
import os
from pathlib import Path

HOME = Path.home() / ".ai_automation"
CFG = HOME / "config.json"
DEFAULTS = {"api_key": "", "model": "gpt-4o", "port": 8000}


def _load() -> dict:
    try:
        return {**DEFAULTS, **json.loads(CFG.read_text(encoding="utf-8"))}
    except Exception:  # noqa: BLE001  (missing or corrupt file -> defaults)
        return dict(DEFAULTS)


def save(**updates) -> None:
    cfg = _load()
    cfg.update({k: v for k, v in updates.items() if v is not None})
    HOME.mkdir(parents=True, exist_ok=True)
    fd = os.open(CFG, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)  # owner-only on macOS/Linux
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def api_key() -> str:
    return _load()["api_key"] or os.getenv("OPENAI_API_KEY", "")


def model() -> str:
    return _load()["model"] or DEFAULTS["model"]


def port() -> int:
    return int(_load()["port"])


def access_password() -> str:
    return os.getenv("AI_AUTOMATION_ACCESS_PASSWORD", "")


def _configured_hosts() -> list[str]:
    return [host.strip() for host in os.getenv("AI_AUTOMATION_ALLOWED_HOSTS", "").split(",")
            if host.strip()]


def allowed_hosts() -> set[str]:
    return {f"localhost:{port()}", f"127.0.0.1:{port()}", *_configured_hosts()}


def tls_files() -> tuple[str | None, str | None]:
    cert = os.getenv("AI_AUTOMATION_TLS_CERT") or None
    key = os.getenv("AI_AUTOMATION_TLS_KEY") or None
    if bool(cert) != bool(key):
        raise RuntimeError("Set both AI_AUTOMATION_TLS_CERT and AI_AUTOMATION_TLS_KEY.")
    if cert and (not Path(cert).is_file() or not Path(key).is_file()):
        raise RuntimeError("The configured TLS certificate or key file does not exist.")
    return cert, key


def bind_host() -> str:
    host = os.getenv("AI_AUTOMATION_HOST", "127.0.0.1").strip()
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if loopback:
        return host
    if len(access_password()) < 16:
        raise RuntimeError("LAN access requires AI_AUTOMATION_ACCESS_PASSWORD with at least 16 characters.")
    tls_files()
    if not os.getenv("AI_AUTOMATION_TLS_CERT"):
        raise RuntimeError("LAN access requires TLS certificate and key paths.")
    if not _configured_hosts():
        raise RuntimeError("LAN access requires AI_AUTOMATION_ALLOWED_HOSTS, including the LAN IP and port.")
    return host


def local_url() -> str:
    scheme = "https" if tls_files()[0] else "http"
    return f"{scheme}://localhost:{port()}"


def access_url() -> str:
    host = os.getenv("AI_AUTOMATION_HOST", "127.0.0.1").strip()
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host.lower() == "localhost"
    if not loopback and _configured_hosts():
        scheme = "https" if tls_files()[0] else "http"
        return f"{scheme}://{_configured_hosts()[0]}"
    return local_url()
