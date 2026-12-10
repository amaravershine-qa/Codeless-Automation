"""
No-code, AI-powered web automation prototype (Playwright + ChatGPT / OpenAI).

Natural-language step -> parsed action -> page snapshot -> element resolution
-> execute -> verify -> structured result. No XPath / ID / CSS needed.

Usage:
    python ai_automation.py --url https://example.com            # interactive
    python ai_automation.py --url file:///.../demo.html --steps steps.txt
"""
import argparse
import asyncio
import difflib
import json
import os
import re
import sys
import time
import weakref
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI
import settings
from playwright.async_api import async_playwright, expect

_clients = weakref.WeakKeyDictionary()


def get_client():
    """One OpenAI client per event loop; rebuilt automatically if the saved key changes."""
    key = settings.api_key()
    if not key:
        raise RuntimeError("OpenAI API key not set. Add it in the Settings panel of the UI.")
    loop = asyncio.get_running_loop()
    cached = _clients.get(loop)
    if not cached or cached[0] != key:
        cached = (key, AsyncOpenAI(api_key=key))
        _clients[loop] = cached
    return cached[1]


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

INTERACT = {"click", "type", "check", "uncheck", "select_radio", "select_option"}
KEY_PRESS = re.compile(r"^\s*(?:press|hit)\s+(?:the\s+)?(enter|return)(?:\s+key)?[.!]?\s*$", re.I)
SELECT_AS = re.compile(r"^\s*select\s+(.+?)\s+as\s+(.+?)\s*[.!]?\s*$", re.I)
POPUP_RE = re.compile(r"\bpop(?:\s|-)?up\b|\b(?:modal|dialog|alert)\b", re.I)
POPUP_DISMISS_RE = re.compile(r"\b(?:dismiss|close|cancel)\b", re.I)
POPUP_ACCEPT_RE = re.compile(r"\b(?:accept|approve|confirm|allow|agree|continue|okay|ok)\b", re.I)
POPUP_CHOOSE_RE = re.compile(r"\b(?:select|choose|click)\b", re.I)
SWITCH_MAIN_FRAME_RE = re.compile(
    r"\b(?:switch|return|go)\s+(?:back\s+)?to\s+(?:the\s+)?(?:main|top[- ]level)\s+(?:screen|page|frame|content)\b", re.I)
SWITCH_PARENT_FRAME_RE = re.compile(
    r"\b(?:switch|return|go)\s+back\s+to\s+(?:the\s+)?(?:previous|parent)(?:\s+(?:screen|page|frame))?\b", re.I)

# --------------------------------------------------------------------------
# 1. Intent parsing (LLM, forced tool call => reliable JSON)
# --------------------------------------------------------------------------
PARSE_TOOL = {
    "name": "parse_step",
    "description": "Convert one natural-language test step into a structured action.",
    "input_schema": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": [
                "navigate", "press_key", "click", "type", "check", "uncheck", "select_radio",
                "select_option", "handle_popup", "switch_frame", "switch_parent_frame",
                "switch_main_frame", "assert_text_present", "assert_visible",
                "assert_hidden", "assert_enabled", "wait_for_element",
                "wait_for_page_load"]},
            "target_description": {"type": "string",
                "description": "For select_option, describe the dropdown, not the desired option."},
            "text": {"type": "string", "description": "Literal text to look for (assert_text_present)."},
            "value": {"type": "string", "description": "Key to press, text to type, option to select, or URL to open. For select_option, this is the option label/value."},
            "popup_action": {"type": "string", "enum": ["dismiss", "accept", "select"],
                "description": "How to handle a popup. Use select when value names a specific popup option."},
            "state": {"type": "string",
                "enum": ["visible", "hidden", "enabled", "attached", "detached"],
                "description": "Target state for wait_for_element."},
            "negate": {"type": "boolean", "description": "True for 'verify ... is NOT ...'."},
            "timeout_ms": {"type": "integer"},
        },
        "required": ["action"],
    },
}
PARSE_SYSTEM = (
    "You convert one user test step into a structured action. "
    "For keyboard commands such as 'Press Enter', use press_key with value 'Enter'; "
    "do not search the page for a key or button. "
    "Use assert_text_present when the user gives literal text to look for; use "
    "assert_visible/assert_hidden/assert_enabled when they refer to an element. "
    "For dropdown commands, use select_option with the dropdown in target_description "
    "and the desired option in value. Interpret both 'Select Gender as Male' and "
    "'Select Male as Gender' as dropdown Gender with value Male. "
    "For popup commands, use handle_popup. Set popup_action to dismiss, accept, or select; "
    "when the user names a particular popup option, use select and put its exact label in value. "
    "For iframe navigation, use switch_frame with the iframe description as target_description; "
    "use switch_parent_frame to return to the previous frame and switch_main_frame to return to the top page. "
    "'Wait till page is loaded' -> wait_for_page_load. 'Wait till X is visible/gone' -> "
    "wait_for_element with state. Never invent values. Keep placeholders such as "
    "{{PASSWORD}} exactly as written. For steps like 'launch/open the start URL, application or site' that give no actual address, use navigate and leave value empty."
)

PICK_TOOL = {
    "name": "pick_element",
    "description": "Choose the element that best matches the user's description.",
    "input_schema": {
        "type": "object",
        "properties": {
            "element_id": {"type": ["string", "null"], "description": "e.g. 'e12', or null if nothing matches."},
            "confidence": {"type": "number", "description": "0..1"},
            "reason": {"type": "string"},
            "alternatives": {"type": "array", "items": {"type": "string"},
                             "description": "Other plausible element ids if ambiguous."},
        },
        "required": ["element_id", "confidence"],
    },
}
PICK_SYSTEM = (
    "You are given a user's description of a web element, the intended action, and a "
    "compact list of page elements. Pick the single best match. If several are equally "
    "plausible, give a low confidence and list them as alternatives. If none match, "
    "return element_id null."
)


async def ask_tool(system, user, tool, max_tokens=400):
    """Force a function call so the model returns schema-shaped JSON."""
    resp = await get_client().chat.completions.create(
        model=settings.model(),
        max_completion_tokens=max_tokens,
        temperature=0,
        messages=[{"role": "system", "content": system},
                  {"role": "user", "content": user}],
        tools=[{"type": "function", "function": {
            "name": tool["name"],
            "description": tool["description"],
            "parameters": tool["input_schema"]}}],
        tool_choice={"type": "function", "function": {"name": tool["name"]}},
    )
    calls = resp.choices[0].message.tool_calls
    if not calls:
        raise RuntimeError("Model returned no function call")
    return json.loads(calls[0].function.arguments)


def normalize_url(raw, start_url=None):
    """Return a valid absolute URL. Falls back to the test case's Start URL when the step
    gives no real address (e.g. 'Launch the Start URL')."""
    raw = (raw or "").strip().strip("\"'")
    if re.match(r"^(https?|file)://", raw, re.I):
        return raw
    if raw and " " not in raw and (
            re.match(r"^(localhost|127\.|\d{1,3}(\.\d{1,3}){3})", raw, re.I) or "." in raw):
        return ("http://" if re.match(r"^(localhost|127\.|\d{1,3}(\.\d{1,3}){3})", raw, re.I)
                else "https://") + raw
    if start_url:
        return normalize_url(start_url)
    raise ValueError(
        f"'{raw or 'empty'}' is not a valid URL. Write the full address (e.g. 'Open https://example.com') "
        "or fill in the Start URL field of the test case.")


def expand_env(value):
    """{{NAME}} placeholders are filled locally; secrets never go to the LLM."""
    if not value:
        return value
    return re.sub(r"\{\{(\w+)\}\}", lambda m: os.environ.get(m.group(1), m.group(0)), value)


# --------------------------------------------------------------------------
# 2. Page snapshot (compact list of elements with temporary ids)
# --------------------------------------------------------------------------
SNAPSHOT_JS = r"""
(mode) => {
  document.querySelectorAll('[data-ai-id]').forEach(e => e.removeAttribute('data-ai-id'));
    const INTER = 'a,button,input,select,textarea,summary,[role=button],[role=link],[role=checkbox],[role=radio],[role=combobox],[role=tab],[role=menuitem],[aria-haspopup],[onclick],[contenteditable=""],[contenteditable=true]';
  const CONTENT = 'h1,h2,h3,h4,h5,h6,p,span,div,li,td,th,label,legend,img[alt],[role=alert],[role=status],[aria-live]';
  const sel = mode === 'interactive' ? INTER : INTER + ',' + CONTENT;
  const clean = s => (s || '').replace(/\s+/g, ' ').trim();
  const isVis = el => {
    const r = el.getBoundingClientRect(), s = getComputedStyle(el);
    return r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && s.opacity !== '0';
  };
  const out = []; let n = 0;
  for (const el of document.querySelectorAll(sel)) {
    const tag = el.tagName.toLowerCase();
    const isForm = ['input', 'select', 'textarea'].includes(tag);
    const own = clean([...el.childNodes].filter(c => c.nodeType === 3).map(c => c.textContent).join(' '));
    const isInter = el.matches(INTER);
    if (!isInter && !own && !(tag === 'img')) continue;
    const full = clean(el.innerText || el.textContent);
    const text = isForm ? '' : (isInter ? full : (own || el.getAttribute('alt') || '')).slice(0, 80);
        const labels = el.labels ? [...el.labels].map(l => clean(l.innerText)).join(' ') : '';
        const labelledBy = (el.getAttribute('aria-labelledby') || '').split(/\s+/)
            .map(id => document.getElementById(id)).filter(Boolean).map(l => clean(l.innerText || l.textContent)).join(' ');
    const sec = el.closest('form,fieldset,section,dialog,[role=dialog],nav,header,footer');
    let section = '';
    if (sec) {
      const h = sec.querySelector('h1,h2,h3,legend');
      section = clean(sec.getAttribute('aria-label') || (h && h.innerText) || sec.tagName.toLowerCase());
    }
    const id = 'e' + (++n);
    el.setAttribute('data-ai-id', id);
    out.push({id, tag, type: (el.getAttribute('type') || '').toLowerCase(),
      role: el.getAttribute('role') || '', text, label: labels,
      placeholder: el.getAttribute('placeholder') || '', name: el.getAttribute('name') || '',
    aria: clean([el.getAttribute('aria-label'), labelledBy].filter(Boolean).join(' ')),
    haspopup: el.getAttribute('aria-haspopup') || '',
    domid: el.id || '', section: section.slice(0, 40),
      visible: isVis(el), enabled: !el.disabled, editable: el.isContentEditable === true});
    if (n >= 400) break;
  }
  return out;
}
"""

TEXT_TYPES = {"", "text", "email", "password", "search", "tel", "url", "number"}
STOP = {"the", "a", "an", "button", "field", "text", "box", "input", "on", "of", "to",
        "click", "for", "in", "radio", "checkbox", "check", "select", "option", "textbox"}


def tokens(s):
    return {w for w in re.findall(r"[a-z0-9]+", (s or "").lower()) if w not in STOP}


def hay(e):
    return " ".join([e["text"], e["label"], e["placeholder"], e["name"], e["aria"], e["domid"]])


def score(target, e):
    t, h = tokens(target), tokens(hay(e))
    if not t:
        return 0.0
    overlap = len(t & h) / len(t)
    ratio = difflib.SequenceMatcher(None, target.lower(), hay(e).lower()).ratio()
    return 0.8 * overlap + 0.2 * ratio


def compatible(snap, action):
    def ok(e):
        t, ty, r = e["tag"], e["type"], e["role"]
        if action == "type":
            return t == "textarea" or (t == "input" and ty in TEXT_TYPES) or e["editable"]
        if action in ("check", "uncheck"):
            return (t == "input" and ty == "checkbox") or r == "checkbox"
        if action == "select_radio":
            return (t == "input" and ty == "radio") or r == "radio"
        if action == "select_option":
            return (t == "select" or r in ("combobox", "listbox")
                    or e.get("haspopup") in ("listbox", "menu", "true"))
        return True

    out = [e for e in snap if ok(e)]
    # custom-styled checkboxes/radios are often visually hidden; keep them
    if action in ("click", "type", "select_option"):
        out = [e for e in out if e["visible"]]
    return out


def orient_select_option(prompt, step, cands):
    """Use page metadata to distinguish dropdown-first and option-first phrasing."""
    match = SELECT_AS.fullmatch(prompt or "")
    if not match or step.get("action") != "select_option" or not cands:
        return step
    first, second = (part.strip() for part in match.groups())
    first_score = max(score(first, e) for e in cands)
    second_score = max(score(second, e) for e in cands)
    if first_score == second_score:
        return step
    target, value = (first, second) if first_score > second_score else (second, first)
    return {**step, "target_description": target, "value": value}


def parse_popup_instruction(prompt):
    """Recognize common popup commands without an extra model call."""
    if not POPUP_RE.search(prompt or ""):
        return None
    quoted = re.search(r"['\"]([^'\"]+)['\"]", prompt)
    specific = re.search(
        r"\b(?:accept|select|choose|click)\s+(?:the\s+)?(.+?)\s+"
        r"(?:option|button)\s+(?:in|on|inside|of)\s+(?:the\s+)?"
        r"(?:pop(?:\s|-)?up|modal|dialog|alert)\b", prompt, re.I)
    if not specific:
        specific = re.search(
            r"\b(?:accept|select|choose|click)\s+(?:the\s+)?"
            r"(?:option|button)\s+(?:named\s+|called\s+)?(.+?)\s+"
            r"(?:in|on|inside|of)\s+(?:the\s+)?"
            r"(?:pop(?:\s|-)?up|modal|dialog|alert)\b", prompt, re.I)
    if not specific and quoted:
        specific = re.search(
            r"\b(?:accept|select|choose|click)\b.*?\b"
            r"(?:in|on|inside|of)\s+(?:the\s+)?"
            r"(?:pop(?:\s|-)?up|modal|dialog|alert)\b", prompt, re.I)
        if specific:
            return {"action": "handle_popup", "popup_action": "select",
                    "value": quoted.group(1).strip()}
    if POPUP_DISMISS_RE.search(prompt):
        return {"action": "handle_popup", "popup_action": "dismiss", "value": ""}
    if specific:
        option = specific.group(1).strip().strip("'\".,!? ")
        option = re.sub(r"^(?:the\s+)?(?:option|button|choice)\s+", "", option, flags=re.I)
        option = re.sub(r"\s+(?:option|button|choice)$", "", option, flags=re.I).strip()
        return {"action": "handle_popup", "popup_action": "select", "value": option}
    named_option = re.search(
        r"\b(?:accept|select|choose|click)\s+(?:the\s+)?(.+?)\s+"
        r"(?:in|on|inside|of)\s+(?:the\s+)?"
        r"(?:pop(?:\s|-)?up|modal|dialog|alert)\b", prompt, re.I)
    if named_option:
        option = named_option.group(1).strip().strip("'\".,!? ")
        option = re.sub(r"^(?:the\s+)?(?:option|button|choice)\s+", "", option, flags=re.I)
        option = re.sub(r"\s+(?:option|button|choice)$", "", option, flags=re.I).strip()
        if option:
            return {"action": "handle_popup", "popup_action": "select", "value": option}
    if POPUP_ACCEPT_RE.search(prompt):
        return {"action": "handle_popup", "popup_action": "select" if quoted else "accept",
                "value": quoted.group(1).strip() if quoted else ""}
    if POPUP_CHOOSE_RE.search(prompt):
        return {"action": "handle_popup", "popup_action": "select",
                "value": quoted.group(1).strip() if quoted else ""}
    return None


def parse_frame_instruction(prompt):
    """Recognize frame navigation and return the frame description, if provided."""
    prompt = prompt or ""
    if SWITCH_MAIN_FRAME_RE.search(prompt):
        return {"action": "switch_main_frame"}
    if SWITCH_PARENT_FRAME_RE.search(prompt):
        return {"action": "switch_parent_frame"}
    if not re.search(r"\b(?:switch|move|focus|enter)\s+(?:to|into)\b", prompt, re.I):
        return None
    target = ""
    match = re.search(
        r"\b(?:switch|move|focus|enter)\s+(?:to|into)\s+(?:the\s+)?"
        r"(?:iframe|frame)\b(?:\s+(?:named|called|titled|with\s+(?:the\s+)?(?:name|title|id|url)))?\s*(.*?)\s*[.!]?\s*$",
        prompt, re.I)
    if match:
        target = match.group(1).strip()
    else:
        match = re.search(
            r"\b(?:switch|move|focus|enter)\s+(?:to|into)\s+(?:the\s+)?(.+?)\s+(?:iframe|frame)\b",
            prompt, re.I)
        if match:
            target = match.group(1).strip()
    target = re.sub(r"^(?:named|called|titled|with\s+(?:the\s+)?(?:name|title|id|url))\s+", "", target, flags=re.I)
    target = target.strip(" \"'.,!?;")
    if target.lower() in {"the", "this", "that", "iframe", "frame"}:
        target = ""
    return {"action": "switch_frame", "target_description": target}


def prefilter(target, cands, k=40):
    if len(cands) <= k:
        return sorted(cands, key=lambda e: -score(target, e)) if target else cands
    return sorted(cands, key=lambda e: -score(target, e))[:k]


def fmt(e):
    parts = [e["id"], f'{e["tag"]}' + (f'[{e["type"]}]' if e["type"] else "") +
             (f' role={e["role"]}' if e["role"] else "")]
    for key in ("text", "label", "placeholder", "name", "aria", "section"):
        if e[key]:
            parts.append(f'{key}="{e[key]}"')
    parts.append("visible" if e["visible"] else "HIDDEN")
    if not e["enabled"]:
        parts.append("DISABLED")
    return " | ".join(parts)


# --------------------------------------------------------------------------
# 3. Element resolution (rules first, LLM when needed)
# --------------------------------------------------------------------------
class Ambiguous(Exception):
    def __init__(self, message, options):
        super().__init__(message)
        self.options = options  # list of element dicts


async def pick(target, action, cands):
    """Return the chosen element dict, or None if nothing matches."""
    if not cands:
        return None
    by_id = {e["id"]: e for e in cands}
    # Fast path 1: only one candidate of the right kind
    if len(cands) == 1 and action in INTERACT:
        return cands[0]
    # Fast path 2: exactly one element whose label/text tokens equal the target tokens
    t = tokens(target)
    if t:
        exact = [e for e in cands if tokens(e["text"]) == t or tokens(e["label"]) == t
                 or tokens(e["placeholder"]) == t or tokens(e["aria"]) == t
                 or tokens(e["name"]) == t or tokens(e["domid"]) == t]
        if len(exact) == 1:
            return exact[0]
    # LLM path
    cands = prefilter(target, cands)
    user = f"Action: {action}\nTarget: {target}\n\nElements:\n" + "\n".join(fmt(e) for e in cands)
    res = await ask_tool(PICK_SYSTEM, user, PICK_TOOL)
    eid = res.get("element_id")
    if not eid or eid not in by_id:
        return None
    if res.get("confidence", 0) < 0.5:
        alts = [by_id[a] for a in [eid] + res.get("alternatives", []) if a in by_id]
        raise Ambiguous(f"Not sure which element you mean by '{target}'.", alts)
    return by_id[eid]


# --------------------------------------------------------------------------
# 4. Network tracking for "page fully loaded"
# --------------------------------------------------------------------------
class NetTracker:
    IGNORE_TYPES = {"websocket", "eventsource", "media"}
    IGNORE_URL = re.compile(r"google-analytics|googletagmanager|doubleclick|hotjar|segment\.|sentry")

    def __init__(self, page):
        self.pending = set()
        page.on("request", self._start)
        page.on("requestfinished", lambda r: self.pending.discard(r))
        page.on("requestfailed", lambda r: self.pending.discard(r))

    def _start(self, req):
        if req.resource_type in self.IGNORE_TYPES or self.IGNORE_URL.search(req.url):
            return
        self.pending.add(req)


OBSERVER_JS = """() => { if (!window.__aiMut) { window.__aiMut = Date.now();
  new MutationObserver(() => { window.__aiMut = Date.now(); })
    .observe(document.documentElement, {subtree: true, childList: true, attributes: true, characterData: true}); } }"""


# --------------------------------------------------------------------------
# 5. Agent: dispatch + execution + verification
# --------------------------------------------------------------------------
@dataclass
class Result:
    ok: bool
    message: str
    step: dict | None = None
    screenshot: str | None = None


class Agent:
    def __init__(self, page, interactive=True, start_url=None, popup_prompts=None):
        self.start_url = start_url
        self.page, self.net, self.n = page, NetTracker(page), 0
        self.active_frame = None
        self.frame_stack = []
        self.interactive = interactive and sys.stdin.isatty()
        self.popup_plans = [
            {"instruction": instruction, "handled": False, "result": ""}
            if (instruction := parse_popup_instruction(prompt)) is not None else None
            for prompt in popup_prompts or []
        ]
        self.popup_commands = [plan for plan in self.popup_plans if plan]
        self.last_native_popup = None
        self.page.on("dialog", self._handle_native_dialog)

    @property
    def surface(self):
        return self.active_frame or self.page

    # ---- public entry -----------------------------------------------------
    async def run(self, prompt) -> Result:
        self.n += 1
        step = None
        try:
            key_press = KEY_PRESS.fullmatch(prompt or "")
            plan = self.popup_plans[self.n - 1] if self.n <= len(self.popup_plans) else None
            if plan and plan["handled"]:
                result, self.last_native_popup = plan["result"], None
                return Result(True, result, plan["instruction"])
            step = ({"action": "press_key", "value": "Enter"} if key_press else
                    plan["instruction"] if plan else
                    parse_popup_instruction(prompt) or
                    parse_frame_instruction(prompt) or
                    await ask_tool(PARSE_SYSTEM, prompt, PARSE_TOOL))
            if step.get("action") == "select_option":
                snap = await self.surface.evaluate(SNAPSHOT_JS, "interactive")
                step = orient_select_option(prompt, step, compatible(snap, "select_option"))
            if step.get("value"):
                step["value"] = expand_env(step["value"])
            msg = await self.dispatch(step)
            if plan and step.get("action") == "handle_popup":
                plan["handled"], plan["result"] = True, msg
            return Result(True, msg, step)
        except Exception as ex:  # noqa: BLE001
            shot = str(ARTIFACTS / f"step{self.n}_fail.png")
            try:
                await self.page.screenshot(path=shot)
            except Exception:  # noqa: BLE001
                shot = None
            return Result(False, f"{type(ex).__name__}: {ex}", step, shot)

    async def dispatch(self, step):
        a = step["action"]
        if a == "press_key":
            key = (step.get("value") or step.get("target_description") or "").strip()
            if not key:
                raise ValueError("Which key should I press?")
            if key.lower() in {"enter", "return", "enter key", "return key"}:
                key = "Enter"
            await self.page.keyboard.press(key)
            return f"Pressed {key}"
        if a == "navigate":
            url = normalize_url(step.get("value"), self.start_url)
            await self.page.goto(url)
            await self.wait_ready(timeout=15000)
            return f"Opened {url}"
        if a == "switch_frame":
            return await self.switch_frame(step.get("target_description", ""))
        if a == "switch_parent_frame":
            previous = self.frame_stack.pop() if self.frame_stack else None
            self.active_frame = previous
            name = previous.name if previous else "main page"
            return f"Switched back to {name or 'parent frame'}"
        if a == "switch_main_frame":
            self.active_frame = None
            self.frame_stack.clear()
            return "Switched back to the main page"
        if a == "handle_popup":
            return await self.handle_popup(step)
        if a in INTERACT:
            return await self.interact(step)
        if a == "assert_text_present":
            return await self.assert_text(step)
        if a in ("assert_visible", "assert_hidden", "assert_enabled"):
            return await self.assert_element(step)
        if a == "wait_for_element":
            return await self.wait_for_element(step)
        if a == "wait_for_page_load":
            await self.wait_ready(timeout=step.get("timeout_ms") or 30000)
            return "Page is fully loaded (document complete, no in-flight requests, DOM stable)"
        raise ValueError(f"Unsupported action {a}")

    async def switch_frame(self, target):
        frames = [frame for frame in self.page.frames if frame.parent_frame is not None]
        if not frames:
            raise LookupError("No iframe is available on the current page.")
        if len(frames) == 1:
            chosen = frames[0]
        else:
            if not tokens(target):
                available = "; ".join(f"{frame.name or frame.url}" for frame in frames)
                raise LookupError(f"More than one iframe is available. Specify one of: {available}")
            ranked = []
            for index, frame in enumerate(frames, 1):
                attrs = {}
                try:
                    element = await frame.frame_element()
                    attrs = await element.evaluate("""el => ({
                      id: el.id || '', name: el.name || '', title: el.title || '',
                      src: el.getAttribute('src') || '', aria: el.getAttribute('aria-label') || ''
                    })""")
                except Exception:  # noqa: BLE001  frame may have detached during inspection
                    pass
                try:
                    content = (await frame.locator("body").inner_text(timeout=1000))[:2000]
                except Exception:  # noqa: BLE001  blank and cross-origin frames may have no body yet
                    content = ""
                fields = {
                    "id": str(index), "text": " ".join([frame.name, frame.url, content]),
                    "label": attrs.get("title", ""), "placeholder": attrs.get("src", ""),
                    "name": attrs.get("name", ""), "aria": attrs.get("aria", ""),
                    "domid": attrs.get("id", ""),
                }
                ranked.append((score(target, fields), frame, fields))
            ranked.sort(key=lambda item: item[0], reverse=True)
            if ranked[0][0] < 0.25:
                available = "; ".join(
                    " ".join(value for value in (fields["name"], fields["label"], fields["domid"], fields["placeholder"], fields["text"][:120]) if value)
                    for _, _, fields in ranked)
                raise LookupError(f"No iframe matched '{target}'. Available frames: {available}")
            if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.03:
                raise LookupError(f"More than one iframe matches '{target}'. Please describe its name, URL, or content more specifically.")
            chosen = ranked[0][1]
        self.frame_stack.append(self.active_frame)
        self.active_frame = chosen
        return f"Switched to iframe {chosen.name or chosen.url or '(unnamed)'}"

    async def _handle_native_dialog(self, dialog):
        plan = next((item for item in self.popup_commands if not item["handled"]), None)
        instruction = plan["instruction"] if plan else {
            "action": "handle_popup", "popup_action": "dismiss", "value": ""}
        action = instruction.get("popup_action", "dismiss")
        if action == "dismiss":
            await dialog.dismiss()
            result = "Native browser popup dismissed"
        else:
            await dialog.accept()
            result = "Native browser popup accepted"
        self.last_native_popup = result
        if plan:
            plan["handled"], plan["result"] = True, result

    async def handle_popup(self, step):
        action, value = step.get("popup_action", "accept"), (step.get("value") or "").strip()
        selectors = ('dialog[open], [role="dialog"], [role="alertdialog"], '
                     '[aria-modal="true"], [class*="modal" i], '
                     '[class*="popup" i], [class*="dialog" i]')
        candidates = self.surface.locator(selectors)
        visible = []
        for index in range(await candidates.count()):
            candidate = candidates.nth(index)
            if await candidate.is_visible():
                nested = await candidate.evaluate(
                    "(el, selector) => { let node = el.parentElement; "
                    "while (node) { if (node.matches(selector)) return true; node = node.parentElement; } "
                    "return false; }", selectors)
                if not nested:
                    visible.append(candidate)
        if not visible:
            if self.last_native_popup:
                result, self.last_native_popup = self.last_native_popup, None
                return result
            raise LookupError("No visible popup or dialog was found.")
        popup = visible[-1]

        async def click_unique(locator, description):
            matches = []
            for index in range(await locator.count()):
                item = locator.nth(index)
                if await item.is_visible():
                    matches.append(item)
            if len(matches) > 1:
                raise LookupError(f"Multiple visible popup controls match {description!r}.")
            if matches:
                await matches[0].click(timeout=3000)
                return True
            return False

        if action == "select":
            if not value:
                raise ValueError("Name the option to select in the popup.")
            pattern = re.compile(r"^" + re.escape(value) + r"$", re.I)
            for role in ("button", "option", "link", "menuitem"):
                if await click_unique(popup.get_by_role(role, name=pattern), value):
                    return f"Selected popup option '{value}'"
            if await click_unique(popup.get_by_text(pattern, exact=True), value):
                return f"Selected popup option '{value}'"
            raise LookupError(f"No visible popup option matches '{value}'.")

        labels = (("Close", "Dismiss", "Cancel", "Not now", "No thanks", "No")
                  if action == "dismiss" else
                  ("Accept", "Agree", "Allow", "Confirm", "Continue", "OK", "Okay", "Yes"))
        pattern = (re.compile(r"^(?:close|dismiss|cancel|not now|no thanks|no)\b", re.I)
                   if action == "dismiss" else
                   re.compile(r"^(?:accept|agree|allow|confirm|continue|okay|ok|yes)\b", re.I))
        for label in labels:
            for role in ("button", "link"):
                if await click_unique(popup.get_by_role(role, name=pattern), label):
                    await popup.wait_for(state="hidden", timeout=3000)
                    result = "dismissed" if action == "dismiss" else "accepted"
                    return f"Popup {result} using '{label}'"
            if await click_unique(popup.get_by_text(pattern, exact=True), label):
                await popup.wait_for(state="hidden", timeout=3000)
                result = "dismissed" if action == "dismiss" else "accepted"
                return f"Popup {result} using '{label}'"
        if action == "dismiss":
            await self.page.keyboard.press("Escape")
            await popup.wait_for(state="hidden", timeout=3000)
            return "Popup dismissed with Escape"
        raise LookupError("No Accept, Agree, Allow, Confirm, Continue, or OK control was found in the popup.")

    # ---- resolution helpers ----------------------------------------------
    async def resolve(self, step, mode):
        target = step.get("target_description", "")
        snap = await self.surface.evaluate(SNAPSHOT_JS, mode)
        cands = compatible(snap, step["action"]) if mode == "interactive" else snap
        try:
            return await pick(target, step["action"], cands)
        except Ambiguous as amb:
            if not self.interactive:
                opts = "; ".join(fmt(e) for e in amb.options)
                raise RuntimeError(f"{amb} Candidates: {opts}")
            print(f"  ? {amb} Pick one:")
            for i, e in enumerate(amb.options, 1):
                print(f"    {i}. {fmt(e)}")
            choice = int(input("  number> ").strip()) - 1
            return amb.options[choice]

    def loc(self, el):
        return self.surface.locator(f'[data-ai-id="{el["id"]}"]')

    # ---- interact ------------------------------------------------------------
    async def interact(self, step):
        a, v = step["action"], step.get("value", "")
        el = await self.resolve(step, "interactive")
        if el is None:
            raise LookupError(f"No element found matching '{step.get('target_description')}'")
        loc, what = self.loc(el), fmt(el)
        await loc.scroll_into_view_if_needed()
        if a == "click":
            await loc.click()
            await asyncio.sleep(0.3)
        elif a == "type":
            await loc.fill(v)
            if el["editable"]:
                await expect(loc).to_have_text(v, timeout=3000)
            else:
                await expect(loc).to_have_value(v, timeout=3000)
        elif a in ("check", "uncheck", "select_radio"):
            want = a != "uncheck"
            try:
                await loc.set_checked(want, timeout=3000)
            except Exception:  # noqa: BLE001  custom-styled input: force
                await loc.set_checked(want, force=True, timeout=3000)
            await expect(loc).to_be_checked(checked=want, timeout=3000)
        elif a == "select_option":
            if not v.strip():
                raise ValueError("Which dropdown option should I select?")
            if el["tag"] == "select":
                try:
                    await loc.select_option(label=v, timeout=3000)
                except Exception:  # noqa: BLE001
                    await loc.select_option(value=v, timeout=3000)
            else:
                await loc.click()
                option_name = re.compile(r"^" + re.escape(v.strip()) + r"$", re.I)
                option = self.surface.get_by_role("option", name=option_name)
                try:
                    await option.first.wait_for(state="visible", timeout=3000)
                except Exception:  # noqa: BLE001  custom menus may omit option roles
                    option = self.surface.get_by_text(option_name)
                    await option.first.wait_for(state="visible", timeout=3000)
                visible = []
                for i in range(await option.count()):
                    candidate = option.nth(i)
                    if await candidate.is_visible():
                        visible.append(candidate)
                if not visible:
                    raise LookupError(f"No visible dropdown option matches '{v}'.")
                if len(visible) > 1:
                    raise LookupError(f"More than one visible dropdown option matches '{v}'.")
                await visible[0].click(timeout=3000)
        return f"{a} -> {what}" + (
            f' (value="{v}")' if v and a == "type" and el["type"] != "password" else
            f' (option="{v}")' if v and a == "select_option" else "")

    # ---- verify ----------------------------------------------------------------
    async def assert_text(self, step):
        text, t = step.get("text"), step.get("timeout_ms") or 5000
        if not text:
            raise ValueError("Which text should I verify? Please include it in the step.")
        loc = self.surface.get_by_text(text).first  # contains, case-insensitive
        try:
            if step.get("negate"):
                await expect(loc).not_to_be_visible(timeout=t)
                return f'Text "{text}" is not visible, as expected'
            await expect(loc).to_be_visible(timeout=t)
            return f'Text "{text}" is present and visible'
        except AssertionError:
            n = await self.surface.get_by_text(text).count()
            raise AssertionError(f'Text "{text}" ' + (
                "exists in the DOM but is hidden" if n else "was not found on the page"))

    async def assert_element(self, step):
        a, neg = step["action"], step.get("negate", False)
        want_hidden = (a == "assert_hidden") != neg if a != "assert_enabled" else False
        el = await self.resolve(step, "content")
        desc = step.get("target_description")
        if el is None:
            if want_hidden:
                return f"No element matching '{desc}' is present (counts as hidden)"
            raise AssertionError(f"No element matching '{desc}' found on the page")
        loc, t = self.loc(el), step.get("timeout_ms") or 5000
        try:
            if a == "assert_enabled":
                await (expect(loc).to_be_disabled(timeout=t) if neg else expect(loc).to_be_enabled(timeout=t))
                return f"{fmt(el)} enabled={not neg}"
            await (expect(loc).to_be_hidden(timeout=t) if want_hidden else expect(loc).to_be_visible(timeout=t))
            return f"{fmt(el)} is {'hidden' if want_hidden else 'visible'}"
        except AssertionError:
            state = "visible" if await loc.is_visible() else "hidden/not rendered"
            raise AssertionError(f"Expected {'hidden' if want_hidden else 'visible'} but element is {state}: {fmt(el)}")

    # ---- waits -------------------------------------------------------------------
    async def wait_ready(self, quiet_ms=500, timeout=30000):
        await self.page.wait_for_load_state("domcontentloaded", timeout=timeout)
        await self.page.evaluate(OBSERVER_JS)
        deadline = time.monotonic() + timeout / 1000
        while True:
            ready = await self.page.evaluate("document.readyState")
            idle = await self.page.evaluate("Date.now() - window.__aiMut")
            if ready == "complete" and not self.net.pending and idle >= quiet_ms:
                return
            if time.monotonic() > deadline:
                pend = [r.url for r in list(self.net.pending)[:3]]
                raise TimeoutError(f"Page not ready after {timeout}ms (readyState={ready}, "
                                   f"{len(self.net.pending)} requests pending {pend}, DOM idle {idle}ms)")
            await asyncio.sleep(0.1)

    async def wait_for_element(self, step):
        state = step.get("state") or "visible"
        timeout = step.get("timeout_ms") or 15000
        desc = step.get("target_description", "")
        deadline = time.monotonic() + timeout / 1000
        llm_calls, first = 0, True
        while time.monotonic() < deadline:
            snap = await self.surface.evaluate(SNAPSHOT_JS, "content")
            cands = prefilter(desc, snap, k=40)
            cheap = bool(cands) and score(desc, cands[0]) >= 0.5
            if first and not cheap and state in ("hidden", "detached"):
                return f"No element matching '{desc}' present, so it is already {state}"
            first = False
            if cheap and llm_calls < 3:  # cheap rule gate keeps LLM calls rare while polling
                llm_calls += 1
                el = await pick(desc, "wait", cands)
                if el:
                    remaining = max(int((deadline - time.monotonic()) * 1000), 500)
                    loc = self.loc(el)
                    if state == "enabled":
                        await expect(loc).to_be_enabled(timeout=remaining)
                    else:
                        await loc.wait_for(state=state, timeout=remaining)
                    return f"{fmt(el)} reached state '{state}'"
            await asyncio.sleep(0.5)
        raise TimeoutError(f"No element matching '{desc}' reached state '{state}' within {timeout}ms")


# --------------------------------------------------------------------------
# 6. CLI
# --------------------------------------------------------------------------
def show(i, prompt, r: Result):
    mark = "PASS" if r.ok else "FAIL"
    print(f"[{mark}] {i}. {prompt}\n        {r.message}")
    if r.screenshot:
        print(f"        screenshot: {r.screenshot}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url")
    ap.add_argument("--steps", help="text file, one natural-language step per line")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--keep-going", action="store_true", help="don't stop at first failure")
    args = ap.parse_args()

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=args.headless)
        page = await browser.new_page(viewport={"width": 1280, "height": 800})
        script_steps = ([line.strip() for line in Path(args.steps).read_text().splitlines()
                         if line.strip() and not line.startswith("#")] if args.steps else [])
        agent = Agent(page, interactive=not args.steps, start_url=args.url,
                      popup_prompts=script_steps)
        if args.url:
            await page.goto(args.url)
        failed = False
        if args.steps:
            for i, line in enumerate(script_steps, 1):
                r = await agent.run(line)
                show(i, line, r)
                if not r.ok:
                    failed = True
                    if not args.keep_going:
                        break
        else:
            print("Type a step (e.g. 'Click on the submit button'). 'quit' to exit.")
            i = 0
            while True:
                line = (await asyncio.to_thread(input, "> ")).strip()
                if line.lower() in ("quit", "exit"):
                    break
                if line:
                    i += 1
                    show(i, line, await agent.run(line))
        await browser.close()
        sys.exit(1 if failed else 0)


if __name__ == "__main__":
    asyncio.run(main())
