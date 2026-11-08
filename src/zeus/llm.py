"""Minimal LLM client — backed by the Claude Code CLI.

This is the thinnest possible wrapper around a chat model. The whole point of
the course is that YOU own the harness, so we keep the provider layer tiny and
readable: one function to call the model, one helper to parse its reply.

Instead of an HTTP API that needs an API key, zeus shells out to the `claude`
command-line tool in headless mode (`claude -p`). That tool is already
authenticated with your Claude Code login — your Claude Pro/Max subscription —
so there is no API key to set and nothing to put in a .env file. To swap
models, change MODEL below (or set ZEUS_MODEL in your environment).
"""

import json
import os
import re
import shutil
import subprocess
import threading

# Which Claude model the CLI should use. These are Claude Code model aliases
# ("sonnet", "opus", "haiku") or a full model id. Sonnet is the default: it has
# a very large context window (room for a whole protocol in one pass) and is far
# cheaper per call than opus. Override per-run with ZEUS_MODEL=opus, etc.
MODEL = os.environ.get("ZEUS_MODEL", "sonnet")

# The CLI binary. Normally just "claude" on your PATH; override with ZEUS_CLAUDE
# if it lives somewhere unusual.
CLAUDE_BIN = os.environ.get("ZEUS_CLAUDE", "claude")

# How long to wait for one call before giving up. A full-codebase audit is a big
# single call and the CLI also spends a few seconds booting, so this is generous.
TIMEOUT_SECONDS = int(os.environ.get("ZEUS_TIMEOUT", "900"))


class UsageLimitError(RuntimeError):
    """The backend refused a call because a usage/rate limit was hit.

    Raised when the CLI reports HTTP 429 / 'usage_limit_reached' (e.g. the
    Claude subscription's 5-hour cap). A distinct type — not a bare
    RuntimeError — so callers can recognise "we are out of quota" and stop
    cleanly while keeping the findings gathered so far, instead of crashing
    with a traceback that throws the whole run away.
    """


def _looks_like_usage_limit(envelope: dict) -> bool:
    """True if a CLI JSON envelope describes a usage/rate-limit rejection."""
    if envelope.get("api_error_status") == 429:
        return True
    code = str(envelope.get("api_error") or "")
    return "usage_limit" in code or "rate_limit" in code


def _usage_limit_message(envelope: dict) -> str:
    """A short, human-readable message from a usage-limit envelope.

    The CLI's "result" field carries the useful part (e.g. "You've hit your
    5-hour limit · resets 9:30pm (Europe/Paris)"), so surface that rather than
    the whole JSON blob.
    """
    result = str(envelope.get("result") or "").strip()
    return result or "Usage/rate limit reached."


def _try_parse_envelope(text: str) -> dict | None:
    """Parse the CLI's JSON envelope, or return None if it isn't JSON.

    Used on the error path, where the CLI may still have printed a JSON
    envelope to stdout even though it exited non-zero.
    """
    try:
        obj = json.loads(text)
    except json.JSONDecodeError, TypeError:
        return None
    return obj if isinstance(obj, dict) else None


# When we want strict JSON back, we cannot rely on an API-level "JSON mode" the
# way the OpenAI SDK offered one. Instead we tell the model plainly, and lean on
# extract_json() below to be tolerant. This instruction is appended to the
# system prompt only when json_mode is on.
_JSON_INSTRUCTION = (
    "\n\nIMPORTANT: Respond with a single valid JSON object and nothing else. "
    "No prose, no markdown, no code fences — just the JSON."
)

# --- Usage accounting -------------------------------------------------------
# Every call's token/cost numbers, from the CLI's JSON envelope. The fan-out in
# orchestrator.py runs lanes in threads, so appends are guarded by a lock
# (list.append is already atomic under the GIL, but the lock makes the intent
# explicit). reset_usage() at the start of a run, usage_summary()/format_usage()
# at the end. cache_read_input_tokens are billed ~10% of fresh input, so they
# are the number that shows prompt caching actually paying off.
_USAGE_LOG: list[dict] = []
_USAGE_LOCK = threading.Lock()

_TOKEN_FIELDS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


def reset_usage() -> None:
    """Forget all recorded usage. Call once at the start of a run."""
    with _USAGE_LOCK:
        _USAGE_LOG.clear()


def _record_usage(envelope: dict, model: str) -> None:
    """Pull the usage block out of one CLI envelope and remember it."""
    usage = envelope.get("usage") or {}
    entry = {field: int(usage.get(field, 0) or 0) for field in _TOKEN_FIELDS}
    entry["model"] = model
    entry["cost_usd"] = float(envelope.get("total_cost_usd") or 0.0)
    with _USAGE_LOCK:
        _USAGE_LOG.append(entry)


def usage_summary() -> dict:
    """Totals across every recorded call: token fields, cost, and call count."""
    with _USAGE_LOCK:
        entries = list(_USAGE_LOG)
    totals = {field: sum(e[field] for e in entries) for field in _TOKEN_FIELDS}
    totals["cost_usd"] = sum(e["cost_usd"] for e in entries)
    totals["calls"] = len(entries)
    return totals


def format_usage() -> str:
    """A short, human-readable usage report for the end of a run."""
    t = usage_summary()
    if t["calls"] == 0:
        return "No model calls recorded."
    billable_in = t["input_tokens"] + t["cache_creation_input_tokens"]
    return "\n".join(
        [
            "=== token usage ===",
            f"  calls:            {t['calls']}",
            f"  input (fresh):    {t['input_tokens']:,}",
            f"  cache writes:     {t['cache_creation_input_tokens']:,}",
            f"  cache reads:      {t['cache_read_input_tokens']:,}  (billed ~10% of fresh)",
            f"  output:           {t['output_tokens']:,}",
            f"  billable input:   {billable_in:,}  (fresh + cache writes)",
            f"  list-price cost:  ${t['cost_usd']:.4f}  (same calls on the metered API)",
        ]
    )


def complete(system: str, user: str, json_mode: bool = True) -> str:
    """Send one system + one user message to the model and return the reply text.

    Args:
        system:    the standing instructions (who the model is, how to answer).
        user:      the actual request (here: the code to audit).
        json_mode: if True, ask the model to return strict JSON. There is no
                   API-level JSON mode here, so we instruct it in the system
                   prompt and parse tolerantly in extract_json().

    Returns:
        The raw text of the model's reply. Parsing is a separate step so the
        caller can decide what to do with it.
    """
    if shutil.which(CLAUDE_BIN) is None:
        raise RuntimeError(
            f"The '{CLAUDE_BIN}' CLI was not found on your PATH. Zeus drives the "
            "Claude Code CLI as its model backend — install Claude Code and log "
            "in (claude.ai Pro/Max or an API key both work), then try again."
        )

    system_prompt = system + (_JSON_INSTRUCTION if json_mode else "")

    # --print            : headless, one shot, print and exit.
    # --output-format json: wrap the reply in a JSON envelope we can parse
    #                       reliably (the actual text lands in its "result").
    # --model            : pick the model (see MODEL above).
    # --system-prompt    : REPLACE Claude Code's default agent persona with ours,
    #                       so the model behaves like the plain auditor we want,
    #                       not a coding agent with tools. The user message goes
    #                       in on stdin, which keeps big codebases off argv.
    cmd = [
        CLAUDE_BIN,
        "--print",
        "--output-format",
        "json",
        "--model",
        MODEL,
        "--system-prompt",
        system_prompt,
    ]

    try:
        proc = subprocess.run(
            cmd,
            input=user,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"The model call timed out after {TIMEOUT_SECONDS}s. Try a smaller "
            "target or fewer files, or raise ZEUS_TIMEOUT."
        )

    if proc.returncode != 0:
        # The CLI may still have printed a JSON envelope to stdout even on a
        # non-zero exit (a 429 does exactly this). Recognise a usage-limit
        # rejection as its own error so callers can keep partial results,
        # rather than dumping the whole envelope as a generic failure.
        envelope = _try_parse_envelope(proc.stdout)
        if envelope is not None and _looks_like_usage_limit(envelope):
            raise UsageLimitError(_usage_limit_message(envelope))
        # Otherwise the CLI prints its own diagnostics to stderr; surface them.
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"The '{CLAUDE_BIN}' CLI exited with an error:\n{detail}")

    # The envelope is a single JSON object. The reply text is in "result";
    # is_error flags a model/tool failure even when the process exited 0.
    try:
        envelope = json.loads(proc.stdout)
    except json.JSONDecodeError:
        raise RuntimeError(
            "Could not parse the CLI's JSON envelope. First 500 chars:\n"
            f"{proc.stdout[:500]}"
        )

    if envelope.get("is_error"):
        # Some failures come back with a 0 exit code but is_error set; a
        # usage-limit rejection can arrive this way too.
        if _looks_like_usage_limit(envelope):
            raise UsageLimitError(_usage_limit_message(envelope))
        raise RuntimeError(
            f"The model reported an error: {envelope.get('result') or envelope}"
        )

    _record_usage(envelope, MODEL)
    return envelope.get("result") or ""


# A code fence looks like ```json ... ``` or ``` ... ```. We strip it if present.
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def extract_json(text: str) -> dict:
    """Parse a JSON object out of a model reply, tolerantly.

    A model can wrap its answer in a code fence or add a stray sentence before
    the braces. This helper handles the common cases:

      1. the reply is already clean JSON,
      2. the reply is wrapped in a ```json ... ``` fence,
      3. there is preamble/trailing text around a single {...} object.

    Returns the parsed dict, or raises ValueError if nothing parses.
    """
    text = text.strip()

    # Case 1: try it as-is first.
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Case 2: strip a surrounding code fence and retry.
    unfenced = _FENCE.sub("", text).strip()
    try:
        return json.loads(unfenced)
    except json.JSONDecodeError:
        pass

    # Case 3: grab the outermost {...} span and parse that. This rescues replies
    # that have chatter before or after the object.
    start = unfenced.find("{")
    end = unfenced.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = unfenced[start : end + 1]
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not parse JSON from model reply:\n{text[:500]}")
