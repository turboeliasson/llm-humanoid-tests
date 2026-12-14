"""OpenAI-compatible adapter: any server that speaks the chat completions protocol with tool calls.

This is for a model you host yourself, behind a server such as Ollama, a llama.cpp server, vLLM or LM Studio.
No agent CLI is involved. This module sends the conversation over HTTP, runs each run_robot_code call itself
through core.call_tool (the function robot_mcp.py uses, so step folders, notes, timings, images and run.json
come out exactly as in the other adapters), sends the result back and repeats. session.mcp_server is not used.
Standard library only.

Select it with --model openai-compat:<model name>, the name the server knows the model by. Configuration, all by
environment variable:

  OPENAI_COMPAT_BASE_URL  the server's address up to and including /v1 (default http://127.0.0.1:11434/v1).
                          The adapter posts to <base URL>/chat/completions. http and https only, no user name,
                          password or query in the address, and redirects are not followed.
  OPENAI_COMPAT_MODEL     the model name, used only when --model is plain "openai-compat".
  OPENAI_COMPAT_API_KEY   optional; leave it unset if the server needs no key. Sent as "Authorization: Bearer <key>".
                          The adapter refuses to start if the key would go over plain http to an address that is not
                          this machine (localhost, 127.x.x.x, ::1), or if it is shorter than 8 characters. It is
                          never written to the transcript, the run folder or stderr: any text that contains it is
                          redacted, and a tool call whose arguments contain it is not run.
  OPENAI_COMPAT_EXTRA     optional JSON object merged into every request, for example
                          {"temperature": 0.2, "reasoning_effort": "high", "stream": true}. It is written to the
                          transcript, so keep secrets out of it. "model", "messages" and "tools" are refused.
  OPENAI_COMPAT_IMAGES    1 (default): camera frames a program attaches with robot.show() go to the model as
                          image_url content parts. 0: for text-only models; the model is told how many frames it
                          was not shown and their file names.

What run.json records (controller/provenance.py): prompt.txt is the task message (the prompt file goes as the system
message, so prompt_via is system_prompt), agent_cli_version is null because there is no CLI, and adapter_settings
holds settings(): the base URL's host and whether it is this machine, the model name sent, the image switch, the
extra request fields and whether a key was sent. Never the key, and no hash of it.

--effort is not sent to the server. run.py records it in run.json as part of the model field, so for this adapter
it is a label. To send a reasoning effort, put "reasoning_effort" in OPENAI_COMPAT_EXTRA; it must then equal
--effort, or the session refuses to start, so run.json cannot record an effort that was not sent.

The loop: the system prompt goes as a system message and the task as the first user message, with one tool,
run_robot_code (name, description and argument schema from core.py, shared with robot_mcp.py). Each reply's tool
calls run in order. A call whose arguments are not a JSON object with a string "code" is answered with an error
message and not run. Images go back in one user message after the turn's tool results, because many servers
accept only text in tool messages. The session ends on a reply without tool calls (final answer); one reply after
core.py refuses a call because the call budget is used up or the task is already marked finished; after
max_calls + 8 replies (the Claude Code adapter's --max-turns); when timeout_s has passed (checked before each
request and each program, a program that is running is not interrupted); or on an error, which is raised so
run.py records it as session_error. HTTP 408, 409, 425, 429 and 5xx answers, dropped connections and replies that
cannot be parsed are retried up to 5 times with exponential backoff (1, 2, 4, 8, 16 s, or the server's
Retry-After, at most 60 s). Other HTTP errors, 401 and 403 included, end the session at once.

The transcript, agent_transcript.jsonl (format "openai-compat-chat/1"), has one JSON object per line, each with
"type" and "t" (Unix time when the line was written):

  session   first line. endpoint, model (the name sent), effort_label (--effort), extra (OPENAI_COMPAT_EXTRA),
            images (true or false), api_key (true if a key was sent, never the key), max_calls, max_turns,
            timeout_s, tools (the tool definitions sent with every request).
  message   every message of the conversation, in order, once: index (0, 1, 2 ...), origin ("prompt" for the
            system prompt and the task, "model" for the model's replies, "tool" for what core.call_tool returned,
            "adapter" for messages the adapter wrote: errors for calls it did not run, and the images or the
            text-only notice after a turn's tool results), message (as sent: role, content, tool_calls,
            tool_call_id). Tool messages also have step (the step number core.py gave the call, or null if it
            did not run) and is_error. In logged messages each image part's data URL reads
            "data:image/png;base64,[omitted]" and the part has file (the PNG's path in the run folder, for example
            step-002/head.png) and sha256 (of the bytes that were sent).
  request   before every HTTP request: turn, attempt (1 for the first try), messages (the request carried the
            first that many messages). The body is {"model": <model>, "messages": [...], "tools": <tools>} plus
            extra, so the session and message lines give it exactly.
  response  after every HTTP request: turn, attempt, status (HTTP status, or null if no answer arrived),
            latency_s. On success also id, model (as the server reported it), finish_reason, usage, stream, and
            reasoning (reasoning text the server returned beside the reply, or null; it is not sent back). On
            failure error (the start of the server's answer) and retry_in_s (null when it gives up).
  end       last line. reason (final_answer, call_limit, task_finished, turn_limit, time_limit or error),
            detail, turns (model replies), calls (tool calls the model made), steps (calls that ran as programs),
            final (the model's last text, or null).
"""
from __future__ import annotations

import base64
import hashlib
import http.client
import ipaddress
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from . import Session

MODEL_PREFIXES = ("openai-compat",)
PREFIX = "openai-compat"
FORMAT = "openai-compat-chat/1"
DEFAULT_BASE_URL = "http://127.0.0.1:11434/v1"
ENV_BASE_URL = "OPENAI_COMPAT_BASE_URL"
ENV_MODEL = "OPENAI_COMPAT_MODEL"
ENV_KEY = "OPENAI_COMPAT_API_KEY"
ENV_EXTRA = "OPENAI_COMPAT_EXTRA"
ENV_IMAGES = "OPENAI_COMPAT_IMAGES"
RESERVED = ("model", "messages", "tools")
MODEL_NAME = re.compile(r"[A-Za-z0-9._/@+-]+(:[A-Za-z0-9._/@+-]+)*")   # what schemas/run-test2.schema.json accepts
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
ATTEMPTS = 6            # the first try and 5 retries
BACKOFF_S = 1.0         # doubled after each failed try
MAX_BACKOFF_S = 60.0
EXTRA_TURNS = 8         # like --max-turns max_calls + 8 in the Claude Code adapter
REDACTED = "[REDACTED:api-key]"
OMITTED = "data:image/png;base64,[omitted]"
MIN_KEY_CHARS = 8       # a shorter key could not be redacted without mangling the transcript
CALL_MARK = re.compile(r"\n\n\[call (\d+) of \d+; -?\d+ left\]\Z")    # how core.run_robot_code ends a program's reply
_sleep = time.sleep     # tests replace this to check the backoff without waiting


def is_local(host: str) -> bool:
    """True for this machine: localhost, *.localhost and loopback addresses."""
    host = host.lower().rstrip(".")
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def endpoint(base_url: str, key: str | None) -> str:
    """The chat completions URL for a base URL. Raises ValueError for anything that could leak the key."""
    u = urllib.parse.urlsplit(base_url.strip())
    if u.scheme not in ("http", "https") or not u.hostname:
        raise ValueError(f"{ENV_BASE_URL} must be an http:// or https:// address with a host name")
    if u.username is not None or u.password is not None:
        raise ValueError(f"{ENV_BASE_URL} must not contain a user name or password; put a key in {ENV_KEY}")
    if u.query or u.fragment:
        raise ValueError(f"{ENV_BASE_URL} must not have a query string or fragment")
    if key and u.scheme != "https" and not is_local(u.hostname):
        raise ValueError(f"refusing to send {ENV_KEY} over plain http to {u.hostname}, which is not this machine. "
                         f"Use an https:// address, or unset {ENV_KEY} if the server needs no key.")
    path = u.path.rstrip("/")
    if not path.endswith("/chat/completions"):
        path += "/chat/completions"
    return urllib.parse.urlunsplit((u.scheme, u.netloc, path, "", ""))


def model_name(model: str) -> str:
    """The model name to send, from --model openai-compat:<name>, or OPENAI_COMPAT_MODEL for plain openai-compat."""
    if model == PREFIX:
        name = os.environ.get(ENV_MODEL, "").strip()
    elif model.startswith(PREFIX + ":"):
        name = model[len(PREFIX) + 1:]
    else:
        raise ValueError(f"use --model {PREFIX}:<model name> (got {model!r})")
    if not name:
        raise ValueError(f"no model name: use --model {PREFIX}:<model name> or set {ENV_MODEL}")
    if not MODEL_NAME.fullmatch(name):
        raise ValueError(f"model name {name!r} has characters run.json cannot record (allowed: letters, digits, . _ / @ + - :)")
    return name


def tool_definition() -> dict:
    """run_robot_code as an OpenAI function tool, from the same definition robot_mcp.py serves."""
    from core import TOOL_DESCRIPTION, TOOL_INPUT_SCHEMA, TOOL_NAME
    return {"type": "function", "function": {"name": TOOL_NAME, "description": TOOL_DESCRIPTION,
                                             "parameters": TOOL_INPUT_SCHEMA}}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None     # a redirect becomes an HTTP error: the Authorization header never follows one


class _TimeUp(Exception):
    pass


class _Failure(Exception):
    def __init__(self, status, message: str, transient: bool, retry_after=None):
        super().__init__(message)
        self.status, self.transient, self.retry_after = status, transient, retry_after


def _content_text(content) -> str | None:
    """Message content as text: a string, or the text parts of a list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    return None


def _reasoning(obj: dict):
    r = obj.get("reasoning_content") or obj.get("reasoning")
    return r if isinstance(r, str) and r else None


def parse_reply(obj) -> dict:
    """A non-streamed chat completion as {content, tool_calls, reasoning, finish_reason, usage, id, model}."""
    choices = obj.get("choices") if isinstance(obj, dict) else None
    if not choices or not isinstance(choices[0], dict):
        raise ValueError("the reply has no choices: " + json.dumps(obj)[:500])
    msg = choices[0].get("message") or {}
    calls = msg.get("tool_calls") or []
    return {"content": _content_text(msg.get("content")), "tool_calls": calls if isinstance(calls, list) else [],
            "reasoning": _reasoning(msg), "finish_reason": choices[0].get("finish_reason"),
            "usage": obj.get("usage"), "id": obj.get("id"), "model": obj.get("model"), "stream": False}


def parse_stream(lines) -> dict:
    """A streamed chat completion (server-sent events) put back together, same shape as parse_reply."""
    out = {"content": None, "tool_calls": [], "reasoning": None, "finish_reason": None, "usage": None, "id": None,
           "model": None, "stream": True}
    text, reasoning, calls = [], [], {}
    for raw in lines:
        line = (raw.decode("utf-8", "replace") if isinstance(raw, bytes) else raw).strip()
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        chunk = json.loads(data)
        if not isinstance(chunk, dict) or chunk.get("error"):
            raise ValueError("the stream reported an error: " + data[:500])
        out["id"] = out["id"] or chunk.get("id")
        out["model"] = out["model"] or chunk.get("model")
        out["usage"] = chunk.get("usage") or out["usage"]
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict) or choice.get("index", 0) != 0:
                continue
            delta = choice.get("delta") or {}
            if isinstance(delta.get("content"), str):
                text.append(delta["content"])
            if _reasoning(delta):
                reasoning.append(_reasoning(delta))
            for i, tc in enumerate(delta.get("tool_calls") or []):
                slot = calls.setdefault(tc.get("index", i), {"id": None, "type": "function",
                                                             "function": {"name": "", "arguments": ""}})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] = fn["name"]
                if isinstance(fn.get("arguments"), str) and isinstance(slot["function"]["arguments"], str):
                    slot["function"]["arguments"] += fn["arguments"]
                elif fn.get("arguments") is not None:
                    slot["function"]["arguments"] = fn["arguments"]
            out["finish_reason"] = choice.get("finish_reason") or out["finish_reason"]
    out["content"] = "".join(text) if text else None
    out["reasoning"] = "".join(reasoning) if reasoning else None
    out["tool_calls"] = [calls[k] for k in sorted(calls)]
    return out


def check_arguments(call: dict, tool_name: str):
    """(arguments, None) for a call that can run, or (None, why not)."""
    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
    if fn.get("name") != tool_name:
        return None, f"there is no tool named {fn.get('name')!r}; the only tool is {tool_name}."
    args = fn.get("arguments")
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except ValueError as e:
            return None, f"the arguments are not valid JSON ({e})."
    if not isinstance(args, dict):
        return None, "the arguments must be a JSON object."
    if not isinstance(args.get("code"), str):
        return None, 'the argument "code" (a string with the program) is missing.'
    if "note" in args and not isinstance(args["note"], str):
        return None, 'the argument "note" must be a string.'
    return args, None


class Chat:
    """One session: the conversation, the HTTP calls and the transcript."""

    def __init__(self, s: Session, call_tool, tool: dict):
        self.s, self.call_tool, self.tool = s, call_tool, tool
        self.key = os.environ.get(ENV_KEY) or None
        if self.key is not None and len(self.key) < MIN_KEY_CHARS:
            raise ValueError(f"{ENV_KEY} is shorter than {MIN_KEY_CHARS} characters. Leave it unset if the server needs "
                             "no key: no placeholder is needed, and a short key cannot be kept out of the logs reliably.")
        base = os.environ.get(ENV_BASE_URL) or DEFAULT_BASE_URL
        self.url = endpoint(base, self.key)
        self.model = model_name(s.model)
        try:
            self.extra = json.loads(os.environ.get(ENV_EXTRA) or "{}")
        except ValueError as e:
            raise ValueError(f"{ENV_EXTRA} is not valid JSON: {e}") from None
        if not isinstance(self.extra, dict):
            raise ValueError(f"{ENV_EXTRA} must be a JSON object")
        if set(self.extra) & set(RESERVED):
            raise ValueError(f"{ENV_EXTRA} must not set {', '.join(sorted(set(self.extra) & set(RESERVED)))}")
        sent = self.extra.get("reasoning_effort")
        if sent is not None and sent != s.effort:
            raise ValueError(f"{ENV_EXTRA} sends reasoning_effort {sent!r} but --effort is {s.effort!r}; "
                             "run.json records --effort, so make them the same")
        flag = os.environ.get(ENV_IMAGES, "1").strip().lower()
        if flag not in ("1", "0", "true", "false", "yes", "no", "on", "off"):
            raise ValueError(f"{ENV_IMAGES} must be 1 or 0")
        self.images = flag in ("1", "true", "yes", "on")
        local = is_local(urllib.parse.urlsplit(self.url).hostname or "")
        handlers = [_NoRedirect] + ([urllib.request.ProxyHandler({})] if local else [])
        self.opener = urllib.request.build_opener(*handlers)
        self.max_turns = s.max_calls + EXTRA_TURNS
        self.wire, self.out, self.ids = [], None, set()
        self.turns = self.calls = self.steps = 0
        self.final = None

    # ---- output that leaves this process: transcript and stderr, both without the key
    def redact(self, text: str) -> str:
        if self.key:
            for form in {self.key, json.dumps(self.key)[1:-1], json.dumps(self.key, ensure_ascii=False)[1:-1]}:
                text = text.replace(form, REDACTED)
        return text

    def log(self, kind: str, **fields) -> None:
        line = json.dumps({"type": kind, "t": round(time.time(), 3), **fields}, ensure_ascii=False, default=str)
        self.out.write(self.redact(line) + "\n")
        self.out.flush()

    def say(self, text: str) -> None:
        print(self.redact(f"openai_compat: {text}"), file=sys.stderr, flush=True)

    def add(self, origin: str, message: dict, logged: dict | None = None, **fields) -> None:
        """Append a message to the conversation and log it (logged: the copy with image data left out)."""
        self.log("message", index=len(self.wire), origin=origin, message=logged or message, **fields)
        self.wire.append(message)

    # ---- HTTP
    def post(self, body: bytes, timeout: float) -> dict:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        req = urllib.request.Request(self.url, data=body, headers=headers, method="POST")
        try:
            with self.opener.open(req, timeout=timeout) as resp:
                try:
                    if "text/event-stream" in resp.headers.get("Content-Type", ""):
                        return parse_stream(resp)
                    return parse_reply(json.loads(resp.read()))
                except (ValueError, TypeError, AttributeError, KeyError, IndexError) as e:
                    raise _Failure(resp.status, f"the reply could not be read: {e}"[:2000], True) from None
        except urllib.error.HTTPError as e:
            try:
                said = e.read(2000).decode("utf-8", "replace")
            except Exception:
                said = ""
            retry_after = e.headers.get("Retry-After") if e.headers else None
            try:
                retry_after = float(retry_after) if retry_after is not None else None
            except ValueError:
                retry_after = None
            raise _Failure(e.code, f"HTTP {e.code}: {said.strip()[:2000]}", e.code in RETRY_STATUS, retry_after) from None
        except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
            raise _Failure(None, f"{type(e).__name__}: {e}"[:2000], True) from None

    def complete(self, turn: int) -> dict:
        body = json.dumps({"model": self.model, "messages": self.wire, "tools": [self.tool], **self.extra}).encode()
        for attempt in range(1, ATTEMPTS + 1):
            left = self.deadline - time.monotonic()
            if left <= 0:
                raise _TimeUp()
            self.log("request", turn=turn, attempt=attempt, messages=len(self.wire))
            t0 = time.monotonic()
            try:
                reply = self.post(body, left)
            except _Failure as f:
                took = round(time.monotonic() - t0, 3)
                wait = min(MAX_BACKOFF_S, f.retry_after if f.retry_after is not None else BACKOFF_S * 2 ** (attempt - 1))
                retry = f.transient and attempt < ATTEMPTS
                if retry and time.monotonic() + wait < self.deadline:
                    self.log("response", turn=turn, attempt=attempt, status=f.status, latency_s=took, error=str(f),
                             retry_in_s=wait)
                    self.say(f"{str(f)[:200]}; retrying in {wait:g} s (try {attempt} of {ATTEMPTS})")
                    _sleep(wait)
                    continue
                self.log("response", turn=turn, attempt=attempt, status=f.status, latency_s=took, error=str(f),
                         retry_in_s=None)
                if retry:
                    raise _TimeUp() from None     # the wait would run past the session's time limit
                if f.status in (401, 403):
                    raise RuntimeError(f"the server refused the request (HTTP {f.status}). Check {ENV_KEY}. "
                                       f"Server said: {str(f)[:300]}") from None
                hint = f" If the model takes no images, set {ENV_IMAGES}=0." if f.status == 400 and self.images else ""
                tries = f"{attempt} tries" if attempt > 1 else "1 try"
                raise RuntimeError(f"request failed after {tries}: {str(f)[:500]}{hint}") from None
            self.log("response", turn=turn, attempt=attempt, status=200, latency_s=round(time.monotonic() - t0, 3),
                     id=reply["id"], model=reply["model"], finish_reason=reply["finish_reason"], usage=reply["usage"],
                     stream=reply["stream"], reasoning=reply["reasoning"])
            return reply
        raise AssertionError("unreachable")

    # ---- tools
    def run_calls(self, calls: list) -> tuple[bool, bool]:
        """Answer every call of one reply. Returns (core refused one, time ran out)."""
        refused = time_up = False
        shown = []
        for call in calls:
            self.calls += 1
            args, problem = check_arguments(call, self.tool["function"]["name"])
            if problem is None and self.key and self.key in json.dumps(args, ensure_ascii=False) + json.dumps(args):
                problem = "the arguments contain the API key, and a program with the key in it is never run."
            if problem is None and time.monotonic() >= self.deadline:
                problem, time_up = "the session time limit was reached.", True
            if problem is not None:
                self.add("adapter", {"role": "tool", "tool_call_id": call["id"], "content": f"Not run: {problem}"},
                         step=None, is_error=True)
                continue
            text, images, is_error = self.call_tool(self.s.run_dir, args)
            mark = None if is_error else CALL_MARK.search(text)
            step = int(mark.group(1)) if mark else None
            if step is None and not is_error:
                refused = True          # core.py's answer when the budget is used up or the task is marked finished
            if step is not None:
                self.steps += 1
                if images:
                    shown.append((step, images))
            self.add("tool", {"role": "tool", "tool_call_id": call["id"], "content": text}, step=step, is_error=is_error)
        if shown:
            self.send_images(shown)
        return refused, time_up

    def send_images(self, shown: list) -> None:
        if not self.images:
            notes = [f"Call {step} attached {len(ims)} image{'s' if len(ims) > 1 else ''} "
                     f"({', '.join(im['name'] for im in ims)})." for step, ims in shown]
            text = " ".join(notes) + " This session is text only, so they are not shown."
            self.add("adapter", {"role": "user", "content": text})
            return
        parts, logged = [], []
        for step, ims in shown:
            label = {"type": "text", "text": f"Images from call {step}: {', '.join(im['name'] for im in ims)}"}
            parts.append(label)
            logged.append(label)
            for im in ims:
                parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + im["png_b64"]}})
                logged.append({"type": "image_url", "image_url": {"url": OMITTED}, "file": f"step-{step:03d}/{im['name']}",
                               "sha256": hashlib.sha256(base64.b64decode(im["png_b64"])).hexdigest()})
        self.add("adapter", {"role": "user", "content": parts}, {"role": "user", "content": logged})

    # ---- the loop
    def run(self) -> None:
        self.deadline = time.monotonic() + self.s.timeout_s
        sent = "reasoning_effort" in self.extra
        self.say(f"{self.model} at {self.url}, images {'on' if self.images else 'off'}, "
                 f"--effort {self.s.effort} {'sent as reasoning_effort' if sent else 'is only a label (not sent)'}")
        with (self.s.run_dir / "agent_transcript.jsonl").open("w", encoding="utf-8") as self.out:
            self.log("session", format=FORMAT, endpoint=self.url, model=self.model, effort_label=self.s.effort,
                     extra=self.extra, images=self.images, api_key=bool(self.key), max_calls=self.s.max_calls,
                     max_turns=self.max_turns, timeout_s=self.s.timeout_s, tools=[self.tool])
            system, first = sent_prompt(self.s)
            self.add("prompt", {"role": "system", "content": system})
            self.add("prompt", {"role": "user", "content": first})
            reason, detail, stop_next = "turn_limit", "", None
            try:
                while self.turns < self.max_turns:
                    self.turns += 1
                    reply = self.complete(self.turns)
                    calls = []
                    for i, c in enumerate(reply["tool_calls"]):
                        c = c if isinstance(c, dict) else {}
                        fn = c.get("function") if isinstance(c.get("function"), dict) else {}
                        args = fn.get("arguments")
                        cid = c.get("id") if isinstance(c.get("id"), str) and c.get("id") not in self.ids else None
                        cid = cid or f"call_{self.turns}_{i + 1}"     # missing or reused ids get a unique one
                        self.ids.add(cid)
                        calls.append({"id": cid, "type": "function",
                                      "function": {"name": fn.get("name"),
                                                   "arguments": args if isinstance(args, str) else json.dumps(args)}})
                    msg = {"role": "assistant", "content": reply["content"] or ""}
                    if calls:
                        msg["tool_calls"] = calls
                    self.add("model", msg)
                    if reply["content"] and reply["content"].strip():
                        self.final = reply["content"]
                    if not calls:
                        reason = stop_next or "final_answer"
                        break
                    refused, time_up = self.run_calls(calls)
                    if time_up:
                        reason = "time_limit"
                        break
                    if stop_next:
                        reason = stop_next
                        break
                    if refused:     # let the model answer core.py's "Stop now and reply with a one-line summary"
                        stop_next = "call_limit" if self.steps >= self.s.max_calls else "task_finished"
                else:
                    detail = f"{self.max_turns} model replies"
            except _TimeUp:
                reason = "time_limit"
            except Exception as e:
                message = self.redact(str(e))
                reason, detail = "error", message if isinstance(e, RuntimeError) else f"{type(e).__name__}: {message}"
                self.log("end", reason=reason, detail=detail, turns=self.turns, calls=self.calls, steps=self.steps,
                         final=self.final)
                raise RuntimeError(detail) from None
            self.log("end", reason=reason, detail=detail, turns=self.turns, calls=self.calls, steps=self.steps,
                     final=self.final)
        self.say(f"session ended: {reason}{' (' + detail + ')' if detail else ''}, {self.steps} programs run")


def sent_prompt(s: Session) -> tuple[str | None, str]:
    """(system prompt, first user message) as run() sends them: the prompt file as the system message, the task as
    the first user message."""
    return s.system_prompt, s.first_message


def cli_version() -> str:
    """There is no agent CLI to ask: this module sends the requests itself."""
    raise NotImplementedError("no agent CLI: the openai_compat adapter sends the chat requests itself")


def settings(s: Session) -> dict:
    """The settings run() will use, read exactly as run() reads them, minus anything secret: never the key and no
    hash of it; any text that contains the key is redacted. Raises ValueError for settings run() would refuse."""
    chat = Chat(s, None, None)
    host = urllib.parse.urlsplit(chat.url).hostname or ""
    out = {"base_url_host": host, "base_url_local": is_local(host), "model_sent": chat.model, "images": chat.images,
           "extra": chat.extra, "api_key_sent": chat.key is not None}
    return json.loads(chat.redact(json.dumps(out)))


def run(s: Session) -> None:
    controller = str(Path(__file__).resolve().parent.parent)
    if controller not in sys.path:
        sys.path.insert(0, controller)
    from core import call_tool
    Chat(s, call_tool, tool_definition()).run()
