# AI test automation (ChatGPT + Playwright), always-on web UI

Write steps in plain English; the model finds the element and Playwright performs
the action in a visible Chromium window. No XPath, IDs or selectors needed.

## One-time setup
```bash
pip install -r requirements.txt
playwright install chromium
python service.py install
```
This starts the server in the background and registers it to start automatically
at every login (Windows Task Scheduler, macOS LaunchAgent, Linux systemd user service).
Your browser opens at the fixed address:

**http://localhost:8000**

Open the **OpenAI settings** panel, paste your API key once and click Save. It is stored
in `~/.ai_automation/config.json` (owner-only permissions) and reused on every run,
including after restarts. From now on just open the URL (bookmark it).

## Using it
1. Enter prompts, one per line (optionally a name and start URL).
2. **Create a test case**: it is listed and saved to `tests.json`.
3. **Run**: Chromium opens (headed) and each step shows pass/fail live. A run stops at
   the first failure; a screenshot is saved to `artifacts/`.

## Managing the service
```bash
python service.py status
python service.py uninstall
```
Logs: `~/.ai_automation/server.log`. To change the port, edit `"port"` in
`config.json` and run `python service.py install` again.

## Notes
- By default, the server listens on 127.0.0.1 and rejects requests from other sites or hostnames.
- The service runs in your user session (not system-wide) because the visible browser
  needs your desktop. It is up whenever you are logged in. On Linux it needs a graphical
  session (DISPLAY/Wayland).
- Run without installing: `python server.py`.
- CLI without UI: `python ai_automation.py --url "file://$(pwd)/demo.html" --steps steps.txt`

## LAN access (macOS)
LAN access is opt-in and requires HTTPS plus a shared password of at least 16 characters.
Install `mkcert`, trust its local CA on the server and each client device, then create a
certificate for the Mac's private LAN IP (replace `192.168.1.20` below):

```bash
brew install mkcert
mkcert -install
mkdir -p ~/.ai_automation
mkcert -cert-file ~/.ai_automation/lan-cert.pem -key-file ~/.ai_automation/lan-key.pem 192.168.1.20
```

Install only `rootCA.pem` from `mkcert -CAROOT` on client devices. Never copy
`rootCA-key.pem` to another device. Then configure and install the service from the project
directory:

```zsh
export AI_AUTOMATION_HOST=0.0.0.0
export AI_AUTOMATION_ALLOWED_HOSTS=192.168.1.20:8000
export AI_AUTOMATION_TLS_CERT="$HOME/.ai_automation/lan-cert.pem"
export AI_AUTOMATION_TLS_KEY="$HOME/.ai_automation/lan-key.pem"
read -s 'AI_AUTOMATION_ACCESS_PASSWORD?Choose a LAN password (16+ characters): '
printf '\n'
.venv/bin/python service.py install
unset AI_AUTOMATION_ACCESS_PASSWORD
```

Allow inbound TCP port 8000 on the private network in the Mac firewall. Other users open
`https://192.168.1.20:8000` and authenticate with username `automation` and the shared
password. The LaunchAgent stores its configuration in a user-only plist. Do not forward
port 8000 from your router; this setup is for a trusted LAN, not public internet access.

## Supported steps
 click, type, press keyboard keys, check/uncheck, select radio, select dropdown option, switch to an iframe, switch back to the previous frame or main page, dismiss/accept a popup or select a named popup option, open URL,
verify text present/absent, verify element visible/hidden/enabled,
wait for element (visible/hidden/enabled/attached/detached), wait for page load.
Use `{{PASSWORD}}` in a step to fill from an environment variable locally, never sent to the model.

## Known limits
shadow DOM is not traversed; no resolution cache or self-healing; no vision
fallback; run results are in memory only (test cases are saved).
