"""
Run the AI Test Automation server in the background, started automatically at login.

    python service.py install      # start now + start at every login
    python service.py uninstall
    python service.py status

It installs a per-user service (not system-wide) because Run opens a visible
Chromium window, which needs your desktop session.
"""
import json
import os
import platform
import plistlib
import ssl
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

import settings

ROOT = Path(__file__).resolve().parent
SERVER = ROOT / "server.py"
NAME = "AI Test Automation"
LABEL = "com.aitestautomation.server"
URL = settings.access_url()
HEALTH_URL = settings.local_url()
SYSTEM = platform.system()
PLIST = Path.home() / "Library/LaunchAgents" / f"{LABEL}.plist"
UNIT = Path.home() / ".config/systemd/user/ai-test-automation.service"


def sh(*cmd, check=True):
    return subprocess.run(cmd, check=check, capture_output=True, text=True)


def running() -> bool:
    try:
        context = ssl._create_unverified_context() if HEALTH_URL.startswith("https:") else None
        with urllib.request.urlopen(HEALTH_URL + "/api/settings", timeout=2, context=context) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


def file_build() -> str:
    files = ("server.py", "ai_automation.py", "settings.py", "index.html")
    return str(int(max((ROOT / f).stat().st_mtime for f in files)))


def running_build():
    try:
        context = ssl._create_unverified_context() if HEALTH_URL.startswith("https:") else None
        with urllib.request.urlopen(HEALTH_URL + "/api/version", timeout=2, context=context) as r:
            return json.load(r)["build"]
    except Exception:  # noqa: BLE001  (old servers have no /api/version)
        return None


def free_port():
    """Stop anything still listening on our port (e.g. an old copy started by hand)."""
    port, me = settings.port(), str(os.getpid())
    try:
        if SYSTEM == "Windows":
            out = sh("netstat", "-ano", "-p", "TCP", check=False).stdout
            pids = {l.split()[-1] for l in out.splitlines() if f":{port} " in l and "LISTENING" in l}
            for pid in pids - {"0", me}:
                sh("taskkill", "/PID", pid, "/F", check=False)
        else:
            try:
                pids = sh("lsof", "-ti", f"tcp:{port}", "-sTCP:LISTEN", check=False).stdout.split()
                for pid in set(pids) - {me}:
                    sh("kill", pid, check=False)
            except FileNotFoundError:
                sh("fuser", "-k", f"{port}/tcp", check=False)
    except FileNotFoundError:
        pass
    time.sleep(1)


def wait_up(timeout=20) -> bool:
    end = time.time() + timeout
    while time.time() < end:
        if running():
            return True
        time.sleep(0.5)
    return False


# ------------------------------------------------------------------ Windows
def win_install():
    exe = Path(sys.executable).with_name("pythonw.exe")  # no console window
    exe = exe if exe.exists() else Path(sys.executable)
    q = lambda s: str(s).replace("'", "''")  # noqa: E731
    ps = f"""
Stop-ScheduledTask -TaskName '{NAME}' -ErrorAction SilentlyContinue
$a = New-ScheduledTaskAction -Execute '{q(exe)}' -Argument '"{q(SERVER)}"' -WorkingDirectory '{q(ROOT)}'
$t = New-ScheduledTaskTrigger -AtLogOn -User $env:USERNAME
$s = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit (New-TimeSpan -Seconds 0) -RestartCount 5 -RestartInterval (New-TimeSpan -Minutes 1)
Register-ScheduledTask -TaskName '{NAME}' -Action $a -Trigger $t -Settings $s -Force | Out-Null
Start-ScheduledTask -TaskName '{NAME}'
"""
    sh("powershell", "-NoProfile", "-Command", ps)


def win_uninstall():
    sh("powershell", "-NoProfile", "-Command",
       f"Stop-ScheduledTask -TaskName '{NAME}' -ErrorAction SilentlyContinue; "
       f"Unregister-ScheduledTask -TaskName '{NAME}' -Confirm:$false", check=False)


# -------------------------------------------------------------------- macOS
def mac_install():
    log = str(settings.HOME / "server.log")
    settings.HOME.mkdir(parents=True, exist_ok=True)
    PLIST.parent.mkdir(parents=True, exist_ok=True)
    job = {
        "Label": LABEL,
        "ProgramArguments": [sys.executable, str(SERVER)],
        "WorkingDirectory": str(ROOT),
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": log,
        "StandardErrorPath": log,
    }
    env_keys = (
        "AI_AUTOMATION_HOST", "AI_AUTOMATION_ALLOWED_HOSTS", "AI_AUTOMATION_ACCESS_PASSWORD",
        "AI_AUTOMATION_TLS_CERT", "AI_AUTOMATION_TLS_KEY",
    )
    environment = {key: os.environ[key] for key in env_keys if os.environ.get(key)}
    if environment:
        job["EnvironmentVariables"] = environment
    with open(PLIST, "wb") as f:
        plistlib.dump(job, f)
    os.chmod(PLIST, 0o600)
    uid = os.getuid()
    sh("launchctl", "bootout", f"gui/{uid}/{LABEL}", check=False)
    sh("launchctl", "bootstrap", f"gui/{uid}", str(PLIST))


def mac_uninstall():
    sh("launchctl", "bootout", f"gui/{os.getuid()}/{LABEL}", check=False)
    PLIST.unlink(missing_ok=True)


# -------------------------------------------------------------------- Linux
def linux_install():
    UNIT.parent.mkdir(parents=True, exist_ok=True)
    UNIT.write_text(f"""[Unit]
Description={NAME}
After=graphical-session.target

[Service]
ExecStart="{sys.executable}" "{SERVER}"
WorkingDirectory={ROOT}
Restart=always
RestartSec=3
Environment=DISPLAY=:0

[Install]
WantedBy=default.target
""")
    # let the service see your desktop session (needed for the visible browser)
    sh("systemctl", "--user", "import-environment", "DISPLAY", "XAUTHORITY",
       "WAYLAND_DISPLAY", "XDG_RUNTIME_DIR", check=False)
    sh("systemctl", "--user", "daemon-reload")
    sh("systemctl", "--user", "enable", "--now", "ai-test-automation.service")
    sh("systemctl", "--user", "restart", "ai-test-automation.service")


def linux_uninstall():
    sh("systemctl", "--user", "disable", "--now", "ai-test-automation.service", check=False)
    UNIT.unlink(missing_ok=True)
    sh("systemctl", "--user", "daemon-reload", check=False)


# --------------------------------------------------------------------- main
ACTIONS = {
    "Windows": (win_install, win_uninstall),
    "Darwin": (mac_install, mac_uninstall),
    "Linux": (linux_install, linux_uninstall),
}


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "install"
    if SYSTEM not in ACTIONS:
        sys.exit(f"Unsupported OS: {SYSTEM}")
    install, uninstall = ACTIONS[SYSTEM]
    if cmd in ("install", "restart"):
        uninstall()   # stop the old service...
        free_port()   # ...and any stray old process still holding the port
        try:
            install()
        except subprocess.CalledProcessError as ex:
            sys.exit(f"Install failed:\n{ex.stderr or ex.stdout}")
        if wait_up():
            print(f"{NAME} is running and will start automatically at every login.")
            print(f"Open: {URL}")
            webbrowser.open(URL)
        else:
            sys.exit(f"Installed, but the server did not respond. Check {settings.HOME / 'server.log'}")
    elif cmd == "uninstall":
        uninstall()
        print("Service removed.")
    elif cmd == "status":
        if not running():
            print(f"{NAME}: not running")
        elif running_build() == file_build():
            print(f"{NAME}: running at {URL} (up to date)")
        else:
            print(f"{NAME}: running at {URL} but with OLD code. Run: python service.py install")
    else:
        sys.exit("Usage: python service.py [install|restart|uninstall|status]")


if __name__ == "__main__":
    main()
