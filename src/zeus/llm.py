"""Minimal LLM client — backed by the Claude Code CLI.

This is the thinnest possible wrapper around a chat model. The whole point of
the course is that YOU own the harness, so we keep the provider layer tiny and
readable: one function to call the model, one helper to parse its reply.

Instead of an HTTP API that needs an API key, zeus shells out to the `claude`
command-line tool in headless mode (`claude -p`). That tool is already
authenticated with your Claude Code login — your Claude Pro/Max subscription —
so there is no API key to set and nothing to put in a .env file. To swap
models, change MODEL below (or set ZEUS_MODEL in your environment).

Not every call deserves the same model. Each call names a role (see
ROLE_MODELS below): the calls where quality decides the result run on MODEL,
and the high-volume, lower-stakes calls run on CHEAP_MODEL. That keeps the
bulk of a run's token spend — and its draw on the subscription's usage cap —
on the cheap model.
"""

import json
import os
import re
import shutil
import subprocess
import threading
from datetime import UTC, datetime

# Which Claude model the CLI should use. These are Claude Code model aliases
# ("sonnet", "opus", "haiku") or a full model id. Sonnet is the default: it has
# a very large context window (room for a whole protocol in one pass) and is far
# cheaper per call than opus. Override per-run with ZEUS_MODEL=opus, etc.
MODEL = os.environ.get("ZEUS_MODEL", "sonnet")

# The model for low-stakes, high-volume calls. Haiku costs ~1/20th of Sonnet per
# token. Set ZEUS_CHEAP_MODEL=sonnet (i.e. equal to MODEL) to turn routing off.
CHEAP_MODEL = os.environ.get("ZEUS_CHEAP_MODEL", "haiku")

# Which model each kind of call uses. Every llm.complete() call names a role:
#   context  - Module 2's protocol summary. Descriptive, one call: cheap.
#   hunter   - round 1 of the general hunter (and the single-shot hunts): the
#              broad pass, on the main model because its recall decides what
#              the run can find.
#   specialist - round 1 of each specialist lane, routed apart from the general
#              hunter. Default "auto" (see _resolve_auto): the cheap model while
#              the prompt fits its cheap price tier, else the main model.
#              Benchmarked (Sonnet vs Haiku specialists, same recall or better
#              on SecondSwap 12->13/23 known bugs, Phi 11->11/15): Haiku cut
#              runs by 42-46% on CoW/SecondSwap (~70k-token prompts) but saved
#              nothing on Phi (~102k tokens, above Haiku's 100K-token tier,
#              where it also wrote ~50k output tokens per call).
#   followup - rounds 2+ of a lane's exclusion loop. Most of a run's calls, and
#              their yield falls off fast: cheap. Extra false positives are
#              fine, because the judge filters them.
#   judge    - reconciles and verifies everything against the code; it is the
#              precision gate, so it stays on the main model.
#   chain    - looks for judged findings that combine into a more severe
#              one: reasoning over code, so the main model.
#   triage   - decides which judged findings a bug bounty would pay for: a
#              judgment call over the whole codebase, so the main model too.
# Any role can be overridden with ZEUS_MODEL_<ROLE>, e.g. ZEUS_MODEL_JUDGE=opus.
ROLE_MODELS = {
    role: os.environ.get(f"ZEUS_MODEL_{role.upper()}", default)
    for role, default in {
        "context": CHEAP_MODEL,
        "hunter": MODEL,
        "specialist": "auto",
        "followup": CHEAP_MODEL,
        "judge": MODEL,
        "chain": MODEL,
        "triage": MODEL,
        "poc": MODEL,
    }.items()
}

# The CLI's --effort levels. Effort sets how much the model thinks, which is
# most of a call's output tokens: on raydium cp-swap the Haiku calls emitted
# ~47k output tokens each (vs ~4k for Sonnet), mostly thinking.
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

# Effort per role. The cheap roles run at "low": context is a summary, and
# follow-up rounds are the low-yield ones whose extra noise the judge filters.
# hunter and judge pass no --effort at all, so they keep the CLI's default -
# their recall and precision decide the run. Override any role with
# ZEUS_EFFORT_<ROLE>, e.g. ZEUS_EFFORT_FOLLOWUP=medium; set it to "" to drop the
# flag and use the CLI default.
ROLE_EFFORTS = {
    role: os.environ.get(f"ZEUS_EFFORT_{role.upper()}", default)
    for role, default in {
        "context": "low",
        "hunter": "",
        "specialist": "",
        "followup": "low",
        "judge": "",
        "chain": "",
        "triage": "",
        "poc": "",
    }.items()
}
for _role, _effort in ROLE_EFFORTS.items():
    if _effort and _effort not in EFFORT_LEVELS:
        raise ValueError(
            f"ZEUS_EFFORT_{_role.upper()}={_effort!r} is not an effort level. "
            f"Use one of {', '.join(EFFORT_LEVELS)}, or empty for the CLI default."
        )


def describe_routing() -> str:
    """One line naming the model (and effort, if set) behind each role."""
    return ", ".join(
        f"{role}={model}" + (f"@{ROLE_EFFORTS[role]}" if ROLE_EFFORTS[role] else "")
        for role, model in ROLE_MODELS.items()
    )


# --- "auto" routing ---------------------------------------------------------
# A role set to "auto" runs on CHEAP_MODEL while its prompt fits the cheap
# model's low price tier, and on MODEL above it. Haiku 5.5 bills prompts up to
# 100K tokens at $0.10/$0.50 per MTok and longer ones at $0.50/$2.50; the
# margin covers the estimate's error.
_AUTO = "auto"
_CHEAP_TIER_MAX_TOKENS = 95_000

# Prompt size is estimated from characters, at the tokens-per-character rate
# measured on this run's earlier calls (in a --specialists run, the context
# call, which reads the same codebase right before the lanes). Before any call
# has been measured, this fallback rate is used (with tools disabled, Phi and
# cp-swap prompts measured ~0.41-0.43 tokens per character).
_FALLBACK_TOKENS_PER_CHAR = 0.43

_AUTO_ANNOUNCED: set[str] = set()


def _tokens_per_char() -> float:
    """Input tokens per prompt character, measured over this run's calls."""
    with _USAGE_LOCK:
        measured = [e for e in _USAGE_LOG if e.get("chars")]
    chars = sum(e["chars"] for e in measured)
    tokens = sum(
        e["input_tokens"]
        + e["cache_creation_input_tokens"]
        + e["cache_read_input_tokens"]
        for e in measured
    )
    return tokens / chars if chars and tokens else _FALLBACK_TOKENS_PER_CHAR


def _resolve_auto(role: str, prompt_chars: int) -> str:
    """The model an "auto" role runs on for a prompt of `prompt_chars`."""
    estimate = int(prompt_chars * _tokens_per_char())
    model = CHEAP_MODEL if estimate <= _CHEAP_TIER_MAX_TOKENS else MODEL
    # Lanes call concurrently; say once per run and role which way it went.
    with _USAGE_LOCK:
        first = role not in _AUTO_ANNOUNCED
        _AUTO_ANNOUNCED.add(role)
    if first:
        side = "fits" if model == CHEAP_MODEL else "is above"
        print(
            f"  [routing] {role} -> {model}: ~{estimate:,}-token prompt {side} "
            f"{CHEAP_MODEL}'s cheap tier (<= {_CHEAP_TIER_MAX_TOKENS:,})",
            flush=True,
        )
    return model


# The CLI binary. Normally just "claude" on your PATH; override with ZEUS_CLAUDE
# if it lives somewhere unusual.
CLAUDE_BIN = os.environ.get("ZEUS_CLAUDE", "claude")

# Prompt caching is OFF for zeus's CLI calls. Each prompt goes in as one user
# message whose tail changes every round (the "already found" list), and every
# lane and role sends a different prompt, so the CLI writes the whole
# ~100k-token prompt to its 1-hour cache - billed at 2x the input price - and
# almost nothing reads it back. Measured on raydium cp-swap: 882,906 tokens
# written vs 25,661 read, about 2/3 of the run's cost. With caching off every
# call bills plain input instead. Set ZEUS_PROMPT_CACHING=1 to turn it back on
# (e.g. to re-measure after changing how prompts are sent).
PROMPT_CACHING = os.environ.get("ZEUS_PROMPT_CACHING", "").lower() in (
    "1",
    "true",
    "yes",
)


def _cli_env() -> dict[str, str]:
    """The environment for each CLI call: ours, plus caching switched off.

    DISABLE_PROMPT_CACHING is the Claude Code CLI's own switch (it also has
    per-model variants); any truthy value disables caching for every model.
    """
    env = dict(os.environ)
    if not PROMPT_CACHING:
        env["DISABLE_PROMPT_CACHING"] = "1"
    return env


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


class LimitNearError(UsageLimitError):
    """A call was not started: the subscription window is nearly used up.

    Raised before a call (see _check_budget) once the 5-hour or 7-day window
    reported by the CLI is at or above PAUSE_AT, so a run pauses cleanly at a
    stage boundary instead of being cut off mid-call. A subclass of
    UsageLimitError, so every "stop and keep what we have" path handles it.
    """


# Stop starting new calls once a usage window is this full (0-1). The CLI
# reports utilization after each call, in steps, and one large call can still
# overshoot, hence a margin below 100%.
PAUSE_AT = float(os.environ.get("ZEUS_PAUSE_AT", "0.95"))

# The latest usage-window state the CLI reported: {"five_hour": {"utilization":
# 0.73, "resetsAt": 1797268800, "status": "allowed"}, "seven_day": {...}}.
# Empty until the first call of the process returns.
_rate_lock = threading.Lock()
_RATE_LIMITS: dict[str, dict] = {}

_WINDOW_NAMES = {"five_hour": "5-hour", "seven_day": "7-day"}


def rate_limits() -> dict[str, dict]:
    """A copy of the latest usage-window state the CLI reported."""
    with _rate_lock:
        return {k: dict(v) for k, v in _RATE_LIMITS.items()}


def clear_rate_limits() -> None:
    """Forget the reported windows (after --wait slept through a reset)."""
    with _rate_lock:
        _RATE_LIMITS.clear()


def _record_rate_limits(info: dict) -> None:
    windows = info.get("unifiedWindows")
    if not isinstance(windows, dict):
        return
    with _rate_lock:
        for name, window in windows.items():
            if isinstance(window, dict):
                _RATE_LIMITS[name] = window


def _clock(ts: float | None) -> str:
    if not ts:
        return "unknown"
    # Shown in local time (the reset times the CLI prints are local too).
    return datetime.fromtimestamp(ts, tz=UTC).astimezone().strftime("%H:%M %a %d %b")


def budget_line() -> str:
    """e.g. '5-hour window: 73% used (resets 18:20 Mon 14 Dec); 7-day: 28%'."""
    limits = rate_limits()
    parts = []
    for key, name in _WINDOW_NAMES.items():
        w = limits.get(key)
        if w and isinstance(w.get("utilization"), (int, float)):
            parts.append(
                f"{name} window {w['utilization']:.0%} used (resets {_clock(w.get('resetsAt'))})"
            )
    return "; ".join(parts) if parts else "usage windows not reported yet"


def blocking_window() -> tuple[str, float] | None:
    """(window name, reset timestamp) of a window at or over PAUSE_AT, if any."""
    for key, w in rate_limits().items():
        used = w.get("utilization")
        if isinstance(used, (int, float)) and (
            used >= PAUSE_AT or w.get("status") == "rejected"
        ):
            return _WINDOW_NAMES.get(key, key), float(w.get("resetsAt") or 0)
    return None


def _check_budget() -> None:
    """Refuse to start a call once a usage window is at or over PAUSE_AT."""
    blocked = blocking_window()
    if blocked:
        name, reset = blocked
        raise LimitNearError(
            f"the {name} usage window is at {PAUSE_AT:.0%} or more "
            f"(resets {_clock(reset)}); pausing before the next call"
        )


def _parse_stream(text: str) -> dict | None:
    """The result envelope of a stream-json reply; records rate-limit events.

    stream-json prints one JSON object per line: an init event, the messages,
    a rate_limit_event with the subscription's usage windows, and a final
    "result" event that has the same shape json mode's single envelope had.
    """
    envelope = None
    for line in (text or "").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "rate_limit_event":
            _record_rate_limits(event.get("rate_limit_info") or {})
        elif event.get("type") == "result":
            envelope = event
    return envelope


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
# at the end. With caching off (the default, see PROMPT_CACHING) both cache
# fields should read 0; if they don't, the CLI ignored the switch.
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
        _AUTO_ANNOUNCED.clear()


def _record_usage(envelope: dict, model: str, role: str, prompt_chars: int = 0) -> None:
    """Pull the usage block out of one CLI envelope and remember it."""
    usage = envelope.get("usage") or {}
    entry = {field: int(usage.get(field, 0) or 0) for field in _TOKEN_FIELDS}
    entry["model"] = model
    entry["role"] = role
    # Prompt length in characters, so "auto" routing can measure tokens/char.
    entry["chars"] = prompt_chars
    # The concrete model id(s) the alias resolved to, from the envelope's
    # modelUsage keys - shows e.g. which Haiku "haiku" actually ran.
    entry["resolved"] = sorted(envelope.get("modelUsage") or {})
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


def usage_by_role() -> dict[str, dict]:
    """Per-role totals, in ROLE_MODELS order, for roles that made calls.

    "input" counts every input token the role sent - fresh, cache writes and
    cache reads - so roles compare by how much they read, whatever caching
    did. "models" lists the model(s) the role actually ran on.
    """
    with _USAGE_LOCK:
        entries = list(_USAGE_LOG)
    by_role: dict[str, dict] = {}
    for e in entries:
        r = by_role.setdefault(
            e["role"],
            {"calls": 0, "input": 0, "output": 0, "cost_usd": 0.0, "models": set()},
        )
        r["calls"] += 1
        r["input"] += (
            e["input_tokens"]
            + e["cache_creation_input_tokens"]
            + e["cache_read_input_tokens"]
        )
        r["output"] += e["output_tokens"]
        r["cost_usd"] += e["cost_usd"]
        r["models"].add(e["model"])
    order = [*ROLE_MODELS, *sorted(set(by_role) - set(ROLE_MODELS))]
    return {
        role: {**by_role[role], "models": sorted(by_role[role]["models"])}
        for role in order
        if role in by_role
    }


def format_usage() -> str:
    """A short, human-readable usage report for the end of a run."""
    t = usage_summary()
    if t["calls"] == 0:
        return "No model calls recorded.\n  usage:            " + budget_line()
    billable_in = t["input_tokens"] + t["cache_creation_input_tokens"]
    lines = [
        "=== token usage ===",
        f"  calls:            {t['calls']}",
        f"  input (fresh):    {t['input_tokens']:,}",
        f"  cache writes:     {t['cache_creation_input_tokens']:,}",
        f"  cache reads:      {t['cache_read_input_tokens']:,}  (billed ~10% of fresh)",
        f"  output:           {t['output_tokens']:,}",
        f"  billable input:   {billable_in:,}  (fresh + cache writes)",
        f"  list-price cost:  ${t['cost_usd']:.4f}  (same calls on the metered API)",
    ]

    # Per-model split, so the effect of role routing is measurable: how many
    # calls and how much of the cost landed on each model.
    with _USAGE_LOCK:
        entries = list(_USAGE_LOG)
    by_model: dict[str, dict] = {}
    for e in entries:
        m = by_model.setdefault(
            e["model"], {"calls": 0, "output": 0, "cost": 0.0, "resolved": set()}
        )
        m["calls"] += 1
        m["output"] += e["output_tokens"]
        m["cost"] += e["cost_usd"]
        m["resolved"].update(e["resolved"])
    lines.append("  by model:")
    for model, m in sorted(by_model.items()):
        resolved = f" ({', '.join(sorted(m['resolved']))})" if m["resolved"] else ""
        lines.append(
            f"    {model}{resolved}: {m['calls']} call(s), "
            f"{m['output']:,} output, ${m['cost']:.4f}"
        )

    # Per-role split: which stage of the pipeline the tokens and cost went to
    # (round-1 hunters vs follow-ups vs judge vs triage vs context), the
    # number each optimization targets. Input per call shows prompt size.
    lines.append("  by role:")
    total_cost = t["cost_usd"] or 1.0
    for role, r in usage_by_role().items():
        lines.append(
            f"    {role:9} {r['calls']:>2} call(s), {r['input']:>9,} input "
            f"({r['input'] // r['calls']:,}/call), {r['output']:>8,} output, "
            f"${r['cost_usd']:.4f} ({100 * r['cost_usd'] / total_cost:.0f}%) "
            f"[{', '.join(r['models'])}]"
        )
    lines.append(f"  usage:            {budget_line()}")
    return "\n".join(lines)


def complete(
    system: str, user: str, json_mode: bool = True, role: str = "hunter"
) -> str:
    """Send one system + one user message to the model and return the reply text.

    Args:
        system:    the standing instructions (who the model is, how to answer).
        user:      the actual request (here: the code to audit).
        json_mode: if True, ask the model to return strict JSON. There is no
                   API-level JSON mode here, so we instruct it in the system
                   prompt and parse tolerantly in extract_json().
        role:      what kind of call this is - a key of ROLE_MODELS, which
                   picks the model. Defaults to "hunter" (the main model).

    Returns:
        The raw text of the model's reply. Parsing is a separate step so the
        caller can decide what to do with it.

    Raises:
        ValueError: if role is not a key of ROLE_MODELS.
    """
    _check_budget()
    if role not in ROLE_MODELS:
        known = ", ".join(ROLE_MODELS)
        raise ValueError(f"Unknown role {role!r}. Known roles: {known}")
    model = ROLE_MODELS[role]
    prompt_chars = len(system) + len(user)
    if model == _AUTO:
        model = _resolve_auto(role, prompt_chars)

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
    # --model            : the model for this call's role (see ROLE_MODELS).
    # --system-prompt    : REPLACE Claude Code's default agent persona with ours,
    #                       so the model behaves like the plain auditor we want.
    #                       The user message goes in on stdin, which keeps big
    #                       codebases off argv.
    # --tools ""         : no tools. Replacing the persona does not remove them:
    #                       the CLI still sent its tool definitions with every
    #                       call - measured 24,662 input tokens for a 1-character
    #                       message, vs 886 with --tools "" - and the model could
    #                       use them mid-audit (read files, run commands), which
    #                       code under audit could try to steer. Zeus puts all
    #                       the code in the prompt; it needs no tools.
    # --strict-mcp-config: and no MCP servers from the user's setup either, so
    #                       none can attach tools of their own.
    # --effort           : only when the role sets one (see ROLE_EFFORTS);
    #                       otherwise the CLI's default applies.
    cmd = [
        CLAUDE_BIN,
        "--print",
        # stream-json (one event per line, --verbose required) rather than
        # json: it also carries a rate_limit_event with the subscription's
        # 5-hour and 7-day utilization, which drives auto-pause (PAUSE_AT).
        "--output-format",
        "stream-json",
        "--verbose",
        "--model",
        model,
        "--system-prompt",
        system_prompt,
        "--tools",
        "",
        "--strict-mcp-config",
    ]
    if ROLE_EFFORTS[role]:
        cmd += ["--effort", ROLE_EFFORTS[role]]

    try:
        proc = subprocess.run(
            cmd,
            input=user,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SECONDS,
            check=False,
            env=_cli_env(),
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
        envelope = _parse_stream(proc.stdout) or _try_parse_envelope(proc.stdout)
        if envelope is not None and _looks_like_usage_limit(envelope):
            raise UsageLimitError(_usage_limit_message(envelope))
        # Otherwise the CLI prints its own diagnostics to stderr; surface them.
        detail = (proc.stderr or proc.stdout or "").strip()
        raise RuntimeError(f"The '{CLAUDE_BIN}' CLI exited with an error:\n{detail}")

    # The "result" event carries the reply text in "result"; is_error flags a
    # model/tool failure even when the process exited 0.
    envelope = _parse_stream(proc.stdout)
    if envelope is None:
        raise RuntimeError(
            "Could not find the CLI's result event. First 500 chars:\n"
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

    _record_usage(envelope, model, role, prompt_chars)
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
