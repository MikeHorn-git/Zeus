"""CLI: point zeus at a directory of contracts and print what it finds.

    python -m zeus.run --solidity                   # scan the default target
    python -m zeus.run --solidity path/to/contracts # a Solidity dir you choose
    python -m zeus.run --rust path/to/program/src   # a Solana/Rust program
    python -m zeus.run --solidity --context         # Module 2: context + single hunt
    python -m zeus.run --solidity --loop            # Module 2: context + 5-round loop
    python -m zeus.run --solidity --loop 3          # Module 2: context + N-round loop
    python -m zeus.run --rust --specialists         # Module 3: context + fan-out (10 rounds/lane) + judge
    python -m zeus.run --rust --specialists 5       # Module 3: same, N rounds per lane
    python -m zeus.run --rust --specialists --patience 0  # never stop a lane early
    python -m zeus.run --rust --specialists --no-trim     # send tests/comments too
    ZEUS_MODEL_JUDGE=fable python -m zeus.run --rejudge target/runs/run-X.json
    python -m zeus.run --triage target/runs/run-X.json --scope immunefi

--save on a --specialists run also stores each lane's findings from before the
judge. --rejudge reloads them (with the same target, language and trimming)
and runs only the judge, so two judge models can be compared on exactly the
same input; add --save to keep the new verdict.

In a --specialists run (with or without --save) the judge reads only the files
the findings are about (the files they cite and the files defining the
functions and types they name), not the whole codebase; --full-judge sends it
everything. --rejudge always sends the whole codebase.

After every judge (--specialists, --rejudge), a triage pass decides which
findings a bug bounty would pay for: REPORT, DOWNGRADE or DROP, with the
deciding file:line (zeus/triage.py). --no-triage skips it. --triage RUN.json
re-runs only triage on a saved run's judged findings. --scope PLATFORM (only
"immunefi" for now) looks up the bounty program that lists the target -
matched from its git remote and Solana program ids - and adds that program's
assets, listed impacts and exclusions, which override the defaults;
--scope immunefi:<slug> picks the program yourself (see zeus/scope.py).

Every loop (--loop and each --specialists lane) stops early once --patience
rounds in a row (default 2) find nothing new; --patience 0 always runs the full
round count.

A language flag is REQUIRED and exclusive: pass exactly one of --solidity or
--rust. It picks both the files to load (.sol vs .rs) and which specialists
fan out, so a run is always one language — you never spend tokens pointing a
Solidity lens at Rust code or vice versa.

With just the language flag this is still the whole L2 harness, end to end:
load the codebase, run the plain agent, print the findings — unchanged from
Module 1. `--context` and `--loop` opt into Module 2's additions
(`zeus/context.py`'s `build_context`, plus `zeus/agent.py`'s
`find_bugs_with_context` and `find_bugs_loop`): `--context` builds a protocol-
context document then runs one context-aware hunt; `--loop` does the same but
runs the exclusion loop for several rounds (5 by default, or pass a number).
`--specialists` opts into Module 3's addition: after building context, it
fans out the chosen language's specialist lenses (`zeus/specialists.py`) AND
Module 2's context-aware general hunter concurrently in one batch (see
`zeus/orchestrator.py`'s `run_specialists_parallel` — the general hunter
rides along as one more lane so the fan-out costs no extra wall-clock time
over running the general hunter alone), then reconciles all lanes' pooled
findings into one final list with an LLM judge (`zeus/judge.py`'s
`judge_findings`). This is the first flag that adds a judge — `--context` and
`--loop` still print their raw findings unscored.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from . import llm
from .agent import find_bugs, find_bugs_loop, find_bugs_with_context
from .chain import chain_findings
from .codebase import load_codebase
from .context import build_context
from .coverage import CoverageError, CoverageGaps, find_gaps
from .fork import ForkError, ForkView, focus
from .judge import judge_findings
from .orchestrator import run_specialists_parallel
from .poc import run_poc
from .schema import Finding, TriageVerdict
from .scope import Scope, ScopeError, build_rules, find_scope, parse_scope_ref
from .specialists import specialists_for
from .triage import triage_findings

# Any .env is already loaded by the package import (see zeus/__init__.py); zeus
# needs no API key, so there is nothing required to load here.

# The repo root: this file is <repo>/src/zeus/run.py. (Before the move to a
# src/ layout it was two levels up, so parent.parent pointed into src/.)
_REPO_ROOT = Path(__file__).resolve().parents[2]

# Default scan target: the SecondSwap contracts that ship with the course.
# Resolved relative to the repo root so it works from anywhere.
DEFAULT_TARGET = _REPO_ROOT / "target" / "src"

# Where --save writes, next to the course's shipped example runs. target/ is
# gitignored, so saved runs never end up in a commit.
# PoC throwaway copies, shared build cache and toolchains (--poc-dir).
POC_DIR = _REPO_ROOT / "target" / "poc-cache"
RUNS_DIR = _REPO_ROOT / "target" / "runs"

# Order severities worst-first when we print.
_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# With triage: worth-reporting first, then by the severity triage assigned.
_VERDICT_RANK = {"REPORT": 0, "DOWNGRADE": 1, "DROP": 2}
_TRIAGE_SEVERITY_RANK = {**_SEVERITY_RANK, "informational": 4}

# Default round count for --loop when no number follows it. Matches the
# 5-round sequences Module 2 measured in zeus/agent.py's find_bugs_loop.
_DEFAULT_LOOP_ROUNDS = 5

# Default per-lane round count for --specialists when no number follows it.
# 10 is the setup Module 3's published numbers were measured with.
_DEFAULT_SPECIALIST_ROUNDS = 10

# Default early-stop patience for every loop (--loop and each --specialists
# lane): stop once this many rounds in a row add nothing new. 0 disables it.
_DEFAULT_PATIENCE = 2

# Every flag _parse_args accepts, listed in the unknown-flag error. Keep in sync
# with the parser below.
_KNOWN_FLAGS = (
    "--solidity",
    "--rust",
    "--specialists",
    "--loop",
    "--context",
    "--patience",
    "--no-trim",
    "--save",
    "--rejudge",
    "--triage",
    "--poc",
    "--poc-dir",
    "--scope",
    "--no-triage",
    "--full-judge",
    "--upstream",
    "--no-chain",
    "--coverage",
    "--resume",
    "--wait",
    "--no-save",
)


@dataclass
class _Args:
    """The parsed command line. Fields, not a tuple, so adding a flag can't
    shift every other value one position over.

    lang is the canonical language ("solidity" or "rust") or None if no
    language flag was passed; lang_conflict is True if both were requested.
    loop_rounds / specialist_rounds are None unless --loop / --specialists
    was passed, in which case they hold the round count (defaults
    _DEFAULT_LOOP_ROUNDS / _DEFAULT_SPECIALIST_ROUNDS); both imply context.
    patience is the early-stop patience for every loop (0 disables it). trim
    is False with --no-trim. rejudge / triage_run are the saved run files
    given to --rejudge / --triage. scope_ref is the --scope value: a platform
    ("immunefi") or platform:slug (see zeus/scope.py). no_triage skips
    the triage step. full_judge sends a --specialists judge the whole codebase
    instead of the files the findings are about (--rejudge always sends it
    all). upstream is the --upstream value (URL[@ref] or a directory) of the
    project the target forks (see zeus/fork.py). no_chain skips the chain
    pass after the judge (see zeus/chain.py). coverage is the --coverage lcov
    report whose untested code the lanes are pointed at (see
    zeus/coverage.py). Runs are always saved to target/runs/ (a --specialists
    run as a checkpoint updated after every stage); no_save deletes the file
    once the run completes, and save (--save) is kept only so old commands
    still parse. resume_run is the --resume checkpoint to continue; wait makes
    a run that reaches the usage limit sleep until it resets and carry on.
    """

    target: Path = DEFAULT_TARGET
    lang: str | None = None
    lang_conflict: bool = False
    use_context: bool = False
    loop_rounds: int | None = None
    specialist_rounds: int | None = None
    patience: int = _DEFAULT_PATIENCE
    trim: bool = True
    rejudge: Path | None = None
    triage_run: Path | None = None
    poc_run: Path | None = None
    poc_dir: Path | None = None
    scope_ref: str | None = None
    no_triage: bool = False
    full_judge: bool = False
    upstream: str | None = None
    no_chain: bool = False
    coverage: Path | None = None
    resume_run: Path | None = None
    wait: bool = False
    no_save: bool = False
    save: bool = False


def _flag_value(argv: list[str], i: int, flag: str, example: str) -> str:
    """The value after `flag` at argv[i], or exit with a usage hint."""
    if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
        return argv[i + 1]
    print(f"error: {flag} needs a value, e.g. {flag} {example}", file=sys.stderr)
    sys.exit(2)


def _parse_args(argv: list[str]) -> _Args:
    """Parse the CLI's tiny surface: an optional target path, the required
    language flag, plus Module 2's and Module 3's opt-in flags.

    Kept as plain argv scanning rather than argparse — this mirrors the rest
    of the harness's philosophy of a few readable lines over a dependency.

    The language flag (--solidity or --rust) is required and mutually
    exclusive: it decides which files load_codebase reads AND which specialists
    fan out, so exactly one language runs per invocation. main() enforces
    presence and exclusivity. See _Args for what each field means.
    """
    args = _Args()
    run_example = "target/runs/run-20261112T101500Z.json"

    def _choose_lang(chosen: str) -> None:
        if args.lang is not None and args.lang != chosen:
            args.lang_conflict = True
        args.lang = chosen

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--solidity":
            _choose_lang("solidity")
        elif arg == "--rust":
            _choose_lang("rust")
        elif arg == "--context":
            args.use_context = True
        elif arg == "--save":
            args.save = True  # the default now; kept so old commands parse
        elif arg == "--no-save":
            args.no_save = True
        elif arg == "--wait":
            args.wait = True
        elif arg == "--resume":
            args.resume_run = Path(_flag_value(argv, i, arg, "RUN.json"))
            i += 1
        elif arg == "--no-trim":
            args.trim = False
        elif arg == "--no-triage":
            args.no_triage = True
        elif arg == "--full-judge":
            args.full_judge = True
        elif arg == "--no-chain":
            args.no_chain = True
        elif arg == "--coverage":
            args.coverage = Path(_flag_value(argv, i, arg, "lcov.info"))
            i += 1
        elif arg == "--upstream":
            args.upstream = _flag_value(
                argv, i, arg, "https://github.com/Uniswap/v2-core@v1.0.1"
            )
            i += 1
        elif arg == "--rejudge":
            args.rejudge = Path(_flag_value(argv, i, arg, run_example))
            i += 1
        elif arg == "--poc-dir":
            args.poc_dir = Path(_flag_value(argv, i, arg, "DIR"))
            i += 1
        elif arg == "--poc":
            args.poc_run = Path(_flag_value(argv, i, arg, run_example))
            i += 1
        elif arg == "--triage":
            args.triage_run = Path(_flag_value(argv, i, arg, run_example))
            i += 1
        elif arg == "--scope":
            args.scope_ref = _flag_value(argv, i, arg, "immunefi")
            i += 1
        elif arg == "--loop":
            args.loop_rounds = _DEFAULT_LOOP_ROUNDS
            # An optional following integer sets the round count: `--loop 3`.
            if i + 1 < len(argv) and argv[i + 1].isdigit():
                i += 1
                args.loop_rounds = int(argv[i])
        elif arg == "--patience":
            # Unlike --loop/--specialists the number is required: a bare
            # --patience has no sensible meaning.
            if i + 1 < len(argv) and argv[i + 1].isdigit():
                i += 1
                args.patience = int(argv[i])
            else:
                print(
                    "error: --patience needs a number, e.g. --patience 2 "
                    "(0 disables early stopping).",
                    file=sys.stderr,
                )
                sys.exit(2)
        elif arg == "--specialists":
            args.specialist_rounds = _DEFAULT_SPECIALIST_ROUNDS
            # Same optional-integer shape as --loop: `--specialists 5`.
            if i + 1 < len(argv) and argv[i + 1].isdigit():
                i += 1
                args.specialist_rounds = int(argv[i])
        elif arg.startswith("-"):
            # Without this, an unknown flag (a typo, or a flag zeus doesn't
            # have, like --effort) would be taken as the target path and the
            # run would go ahead silently without the setting.
            print(
                f"error: unknown flag {arg}. Known flags: {', '.join(_KNOWN_FLAGS)}",
                file=sys.stderr,
            )
            sys.exit(2)
        else:
            args.target = Path(arg)
        i += 1

    return args


def _print_finding(
    index: int, finding: Finding, verdict: TriageVerdict | None = None
) -> None:
    """Pretty-print one finding as a readable block, with its triage verdict
    on top when triage ran."""
    print(f"\n[{index}] {finding.severity.upper()}  —  {finding.title}")
    if finding.combines:
        print(f"    chains:   {' + '.join(finding.combines)}")
    if verdict is not None:
        print(
            f"    triage:   {verdict.verdict} ({verdict.severity})"
            + (f" [rule: {verdict.rule}]" if verdict.rule else "")
            + f" — trigger: {verdict.trigger}"
        )
        print(f"    why:      {verdict.reason}")
    print(f"    location: {finding.location}")
    print(f"    what:     {finding.description}")
    print(f"    impact:   {finding.impact}")
    print("    exploit:")
    for step_no, step in enumerate(finding.exploit_steps, start=1):
        print(f"      {step_no}. {step}")


def _save_run(
    findings: list[Finding],
    target: Path,
    codebase_chars: int,
    agent: str,
    lang: str,
    trim: bool,
    codebase_sha256: str,
    lanes: dict[str, list[Finding]] | None = None,
    rejudged_from: Path | None = None,
    full_judge: bool = False,
    triage: list[TriageVerdict | None] | None = None,
    scope: Scope | None = None,
    triaged_from: Path | None = None,
    judge_decisions: list[dict] | None = None,
    fork: ForkView | None = None,
    coverage: CoverageGaps | None = None,
    path: Path | None = None,
    status: dict | None = None,
    context: str | None = None,
    usage_sessions: list | None = None,
) -> Path:
    """Write the findings to target/runs/ as JSON, matching the shape of the
    course's shipped example runs (a _meta block plus a findings array).

    For a --specialists (or --rejudge) run, `lanes` holds each lane's raw
    findings from BEFORE the judge, saved under "lanes" so --rejudge can run
    another judge over exactly the same input. codebase_sha256 fingerprints
    the exact blob the judge saw, so a re-judge can tell if the code changed.
    When triage ran, "triage" holds one verdict per finding, in the same order
    as "findings" (null where triage gave none).

    The filename is timestamped so it never clobbers run-1.json..run-4.json.
    `path` overwrites a given file instead: a --specialists run's checkpoint,
    saved after every stage with `status` (complete or not, which stages are
    done, each lane's progress, the flags to resume with) and the protocol
    `context`, so --resume can continue it. usage_sessions keeps the cost of
    the sessions before a resume. Returns the path written.
    """
    if path is None:
        path = _new_run_path()

    meta = {
        "note": "Output of zeus, captured as returned (not cherry-picked).",
        # Absolute, so --rejudge can reload it from any working directory.
        "target": str(target.expanduser().resolve()),
        "lang": lang,
        "codebase_chars": codebase_chars,
        "codebase_sha256": codebase_sha256,
        "agent": agent,
        "backend": "claude-code-cli",
        "models": dict(llm.ROLE_MODELS),
        "efforts": dict(llm.ROLE_EFFORTS),
        "prompt_caching": llm.PROMPT_CACHING,
        "trimmed": trim,
        "judge_codebase": "full" if full_judge else "files the findings are about",
        # How the target compares with its upstream, when --upstream was given.
        "fork": fork.summary() if fork else None,
        # The test-coverage gaps the lanes were pointed at, with --coverage.
        "coverage": coverage.summary() if coverage else None,
        # What this run's model calls cost, overall and per pipeline stage.
        "usage": {"totals": llm.usage_summary(), "by_role": llm.usage_by_role()},
        # Complete, or a checkpoint --resume can continue (see run.main).
        "status": status or {"complete": True},
    }
    if usage_sessions:
        meta["usage_sessions"] = usage_sessions
    if rejudged_from is not None:
        meta["rejudged_from"] = str(rejudged_from)
    if triaged_from is not None:
        meta["triaged_from"] = str(triaged_from)
    if triage is not None:
        meta["triage_scope"] = (
            {
                "platform": scope.platform,
                "slug": scope.slug,
                "url": scope.url,
                "match": scope.match,
            }
            if scope
            else None
        )
    payload: dict = {
        "_meta": meta,
        "findings": [f.model_dump() for f in findings],
    }
    if triage is not None:
        payload["triage"] = [v.model_dump() if v else None for v in triage]
    if judge_decisions is not None:
        payload["judge_decisions"] = judge_decisions
    if lanes is not None:
        payload["lanes"] = {
            key: [f.model_dump() for f in lane] for key, lane in lanes.items()
        }
    if context is not None:
        payload["context"] = context
    # Write then rename, so a crash mid-write never leaves a torn checkpoint.
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    tmp.replace(path)
    return path


def _new_run_path() -> Path:
    """A fresh timestamped target/runs/run-<UTC>.json that doesn't exist yet."""
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = RUNS_DIR / f"run-{stamp}.json"
    # Two saves in the same second (e.g. a quick --rejudge right after its
    # source run) would otherwise share a name, and the second would overwrite
    # the first - possibly the very file being re-judged.
    n = 1
    while path.exists():
        path = RUNS_DIR / f"run-{stamp}-{n}.json"
        n += 1
    return path


def _wait_for_reset() -> None:
    """--wait: sleep until the usage window that stopped the run resets.

    Uses the reset time the CLI reported (llm.blocking_window), plus a minute
    of margin; 15 minutes if none was reported. The machine is kept awake
    with systemd-inhibit when available - a suspend would freeze the wait.
    """
    blocked = llm.blocking_window()
    now = time.time()
    seconds = int(blocked[1] - now) + 60 if blocked and blocked[1] > now else 900
    until = (
        datetime.fromtimestamp(now + seconds, tz=UTC)
        .astimezone()
        .strftime("%H:%M %a %d %b")
    )
    print(
        f"\n[--wait: sleeping until {until} for the usage window to reset]", flush=True
    )
    if shutil.which("systemd-inhibit"):
        subprocess.run(
            [
                "systemd-inhibit",
                "--what=sleep",
                "--why=zeus --wait",
                "sleep",
                str(seconds),
            ],
            check=False,
        )
    else:
        time.sleep(seconds)
    llm.clear_rate_limits()
    print("[--wait: resuming]\n", flush=True)


def _load_run(
    path: Path, need_lanes: bool
) -> tuple[dict, dict[str, list[Finding]] | None, list[Finding]]:
    """Read a saved run: its _meta, pre-judge lanes (None if absent) and judged
    findings - for --rejudge (which needs the lanes) and --triage.

    Exits with a one-line error (not a traceback) if the file is unreadable,
    or has no saved lanes when they are needed - only --specialists runs made
    with --save (or auto-saved after a usage limit) carry them.
    """
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        print(f"error: cannot read run file {path}: {err}", file=sys.stderr)
        sys.exit(2)
    if need_lanes and "lanes" not in payload:
        print(
            f"error: {path} has no saved lane findings. Only --specialists runs "
            "made with --save (or auto-saved after a usage limit) carry them.",
            file=sys.stderr,
        )
        sys.exit(2)
    lanes = None
    if "lanes" in payload:
        lanes = {
            key: [Finding(**item) for item in items]
            for key, items in payload["lanes"].items()
        }
    findings = [Finding(**item) for item in payload.get("findings", [])]
    return payload["_meta"], lanes, findings


def _print_judge_decisions(decisions: list[dict], n_final: int) -> None:
    """Summarise what the judge did with the lane findings: how many it kept
    (and merged), and each one it dropped or didn't account for, with why.

    This is where a finding that a lane found but the run doesn't report can
    be traced. The full list goes into the saved run as judge_decisions.
    """
    kept = [d for d in decisions if d["action"] == "kept"]
    dropped = [d for d in decisions if d["action"] == "dropped"]
    lost = [d for d in decisions if d["action"] == "unaccounted"]
    sources: dict[str, int] = {}
    for d in kept:
        sources[d["into"]] = sources.get(d["into"], 0) + 1
    merges = sum(1 for n in sources.values() if n > 1)
    print(
        f"[judge] {len(decisions)} lane finding(s) -> {n_final} final: "
        f"{len(kept)} kept ({merges} merged group(s)), {len(dropped)} dropped"
        + (f", {len(lost)} UNACCOUNTED" if lost else "")
    )
    shown = 25
    for d in (dropped + lost)[:shown]:
        why = d.get("reason") or "no decision from the judge"
        print(
            f"  {d['action']:11} {d['pool']:>4} [{d['lane']}] {d['title'][:70]} — {why[:120]}"
        )
    if len(dropped) + len(lost) > shown:
        print(f"  ... {len(dropped) + len(lost) - shown} more (all saved with --save)")
    print()


def _dedup(findings: list[Finding]) -> list[Finding]:
    """Drop obvious duplicates by (title, location), case-insensitive, first
    seen wins.

    Used only for the degraded fallback when the judge is skipped (usage limit):
    the judge normally does the real cross-lane reconciliation, so this just
    trims the most obvious repeats so the raw pooled dump is readable. It is
    intentionally conservative — it never merges findings that differ in title
    or location, so it cannot hide a distinct bug.
    """
    seen: set[tuple[str, str]] = set()
    out: list[Finding] = []
    for f in findings:
        key = (f.title.strip().lower(), f.location.strip().lower())
        if key in seen:
            continue
        seen.add(key)
        out.append(f)
    return out


def main() -> None:
    args = _parse_args(sys.argv[1:])
    target, lang, trim = args.target, args.lang, args.trim
    use_context, loop_rounds = args.use_context, args.loop_rounds
    specialist_rounds, patience = args.specialist_rounds, args.patience
    rejudge, triage_run = args.rejudge, args.triage_run
    # Runs are always saved; --no-save deletes the file once the run completes.
    save = not args.no_save

    # --poc RUN.json: prove a saved run's reportable findings (see zeus/poc.py).
    if args.poc_dir is not None and args.poc_run is None:
        print("error: --poc-dir only goes with --poc.", file=sys.stderr)
        sys.exit(2)
    if args.poc_run is not None:
        run_poc(args.poc_run, save, RUNS_DIR, args.poc_dir or POC_DIR)
        return

    # --resume RUN.json: continue a --specialists run from its checkpoint, with
    # the flags it was started with. Only the stages (and lane rounds) not done
    # yet run; see the checkpoint helpers further down.
    resume_payload: dict | None = None
    if args.resume_run is not None:
        if (
            specialist_rounds is not None
            or loop_rounds is not None
            or use_context
            or rejudge is not None
            or triage_run is not None
        ):
            print(
                "error: --resume continues a saved run with its own flags; drop "
                "--specialists, --loop, --context, --rejudge and --triage.",
                file=sys.stderr,
            )
            sys.exit(2)
        try:
            resume_payload = json.loads(args.resume_run.read_text())
            meta = resume_payload["_meta"]
            status = meta.get("status") or {}
        except (OSError, ValueError, KeyError, TypeError) as err:
            print(f"error: cannot read {args.resume_run}: {err}", file=sys.stderr)
            sys.exit(2)
        if status.get("complete", True):
            print(
                f"error: {args.resume_run} is complete; nothing to resume.",
                file=sys.stderr,
            )
            sys.exit(2)
        saved = status.get("args", {})
        target, lang = Path(meta["target"]), meta["lang"]
        trim = meta.get("trimmed", True)
        specialist_rounds = saved.get("rounds", _DEFAULT_SPECIALIST_ROUNDS)
        patience = saved.get("patience", _DEFAULT_PATIENCE)
        args.upstream = saved.get("upstream")
        args.coverage = Path(saved["coverage"]) if saved.get("coverage") else None
        args.full_judge = saved.get("full_judge", False)
        args.no_chain = saved.get("no_chain", False)
        args.no_triage = saved.get("no_triage", False)
        args.scope_ref = saved.get("scope")
        done = ", ".join(status.get("stages", [])) or "nothing yet"
        print(f"Resuming {args.resume_run} (done: {done})")

    # --rejudge (re-run only the judge, over a saved run's lanes) and --triage
    # (re-run only triage, over a saved run's judged findings) both start from
    # a saved run. Target, language and trimming come from that run, so the
    # model sees the same code the original run saw.
    saved_meta: dict = {}
    saved_lanes: dict[str, list[Finding]] | None = None
    saved_findings: list[Finding] = []
    source_run = rejudge or triage_run
    if rejudge is not None and triage_run is not None:
        print(
            "error: pick one of --rejudge or --triage (a re-judge is triaged "
            "anyway, unless you pass --no-triage).",
            file=sys.stderr,
        )
        sys.exit(2)
    if triage_run is not None and args.no_triage:
        print("error: --triage and --no-triage contradict each other.", file=sys.stderr)
        sys.exit(2)
    if source_run is not None:
        flag = "--rejudge" if rejudge is not None else "--triage"
        if specialist_rounds is not None or loop_rounds is not None or use_context:
            print(
                f"error: {flag} works on a saved run; drop --specialists, "
                "--loop and --context.",
                file=sys.stderr,
            )
            sys.exit(2)
        saved_meta, saved_lanes, saved_findings = _load_run(
            source_run, need_lanes=rejudge is not None
        )
        if lang is not None and lang != saved_meta["lang"]:
            print(
                f"error: {source_run} is a {saved_meta['lang']} run; drop --{lang}.",
                file=sys.stderr,
            )
            sys.exit(2)
        lang = saved_meta["lang"]
        target = Path(saved_meta["target"])
        trim = saved_meta.get("trimmed", True)

    # --scope PLATFORM[:slug]: checked now (platform name, a mode that triages)
    # so a typo fails before anything runs; the lookup itself, which needs the
    # target and the network, happens once the banner is printed below.
    for flag, value in (("--upstream", args.upstream), ("--coverage", args.coverage)):
        if value is not None and specialist_rounds is None:
            print(
                f"error: {flag} focuses the hunting lanes, so it needs --specialists.",
                file=sys.stderr,
            )
            sys.exit(2)

    if args.scope_ref is not None:
        try:
            parse_scope_ref(args.scope_ref)
        except ScopeError as err:
            print(f"error: {err}", file=sys.stderr)
            sys.exit(2)
        if args.no_triage or (specialist_rounds is None and source_run is None):
            print(
                "error: --scope only applies to triage, which runs with "
                "--specialists, --rejudge and --triage (not with --no-triage).",
                file=sys.stderr,
            )
            sys.exit(2)

    # The language flag is required and exclusive: it picks both the files to
    # load and the specialists to run, so a run is always exactly one language.
    if args.lang_conflict:
        print(
            "error: choose only one language — pass --solidity OR --rust, not both.",
            file=sys.stderr,
        )
        sys.exit(2)
    if lang is None:
        print(
            "error: a language is required. Pass --solidity for .sol contracts "
            "or --rust for .rs programs. Running one language "
            "loads only its files and runs only its specialists, which keeps "
            "token usage down.",
            file=sys.stderr,
        )
        sys.exit(2)

    # Start token accounting fresh, so the summary at the end covers only this run.
    llm.reset_usage()

    caching = "on" if llm.PROMPT_CACHING else "off"
    print(f"Models: {llm.describe_routing()} (prompt caching {caching})")

    # Look the bounty program up before any model call, so a target with no
    # matching program fails here rather than after a paid hunt.
    rules: str | None = None
    program_scope: Scope | None = None
    if args.scope_ref is not None:
        try:
            program_scope = find_scope(args.scope_ref, target)
        except ScopeError as err:
            print(f"error: {err}", file=sys.stderr)
            sys.exit(2)
        rules = build_rules(program_scope)
        print(
            f"Scope: {program_scope.name} on {program_scope.platform} "
            f"({program_scope.match}) — {program_scope.url}"
        )

    trimming = (
        "trimming test code, plain comments, blank lines" if trim else "untrimmed"
    )
    print(f"Loading {lang} codebase from: {target} ({trimming})")
    codebase = load_codebase(str(target), lang, trim=trim)
    codebase_sha256 = hashlib.sha256(codebase.encode("utf-8")).hexdigest()
    if program_scope is not None:
        loaded = re.findall(r"^// FILE: (.+)$", codebase, re.MULTILINE)
        covered = [program_scope.covers(f) for f in loaded]
        if None not in covered:
            unlisted = [f for f, c in zip(loaded, covered, strict=True) if not c]
            shown = ", ".join(unlisted[:15]) + (", ..." if len(unlisted) > 15 else "")
            print(
                f"Scope: {len(loaded) - len(unlisted)}/{len(loaded)} loaded files are "
                "listed in-scope assets"
                + (f"; not listed: {shown}" if unlisted else "")
            )
    # --upstream: the lanes hunt a codebase focused on what the fork changed;
    # context, judge and triage keep the full one (see zeus/fork.py).
    fork_view: ForkView | None = None
    if args.upstream is not None:
        try:
            fork_view = focus(codebase, target, lang, args.upstream)
        except ForkError as err:
            print(f"error: {err}", file=sys.stderr)
            sys.exit(2)
        print(
            f"Fork of {fork_view.upstream}: {len(fork_view.identical)} identical "
            f"file(s) (declarations only), {len(fork_view.modified)} modified "
            f"({sum(n for _, n in fork_view.modified.values())} changed lines), "
            f"{len(fork_view.new)} new"
            + (
                f"; {fork_view.duplicate_units} duplicate contract(s) collapsed"
                if fork_view.duplicate_units
                else ""
            )
            + f". Lanes read {len(fork_view.blob):,} of {len(codebase):,} chars "
            f"({100 * len(fork_view.blob) // len(codebase)}%)."
        )

    # --coverage: a short note listing the code the project's tests never run,
    # put at the top of the lanes' codebase (see zeus/coverage.py).
    gaps: CoverageGaps | None = None
    if args.coverage is not None:
        audited = re.findall(r"^// FILE: (.+)$", codebase, re.MULTILINE)
        try:
            gaps = find_gaps(args.coverage, target, audited)
        except CoverageError as err:
            print(f"error: {err}", file=sys.stderr)
            sys.exit(2)
        print(
            f"Coverage ({args.coverage.name}): "
            f"{sum(map(len, gaps.untested_functions.values()))} untested "
            "state-changing function(s), "
            f"{sum(map(len, gaps.untaken_branches.values()))} branch line(s) never "
            f"taken, in {gaps.matched_files}/{len(audited)} audited file(s)"
            + (
                f"; skipped as older than the code: {', '.join(gaps.stale_files)}"
                if gaps.stale_files
                else ""
            )
        )
    if source_run is not None and codebase_sha256 != saved_meta.get("codebase_sha256"):
        print(
            "warning: the code under the target changed since that run, so this "
            "pass sees different code than the original run did."
        )

    # --loop and --specialists both imply a context pass too (find_bugs_loop
    # and the specialist fan-out both always reason over invariants, same as
    # find_bugs_with_context) - so check them first. The plain (no-flag)
    # branch below prints the single combined line Module 1 shipped,
    # byte-for-byte - the two-step "Loaded... / Building context..." staging
    # only applies to Module 2/3's new paths, which have an extra step to
    # narrate.
    # findings and judge_skipped are set inside the dispatch below. Pre-binding
    # them means the usage-limit handler can always reason about what, if
    # anything, was gathered before the limit was hit.
    findings: list[Finding] = []
    judge_skipped = False
    verdicts: list[TriageVerdict | None] | None = None

    # A --specialists run keeps a checkpoint: the run file, rewritten after
    # the context, every lane round, the judge, the chain pass and triage,
    # marked incomplete until the end. A usage limit (or the auto-pause
    # threshold, llm.PAUSE_AT), a crash or a suspend then loses nothing, and
    # --resume continues from it. stages lists what is done; lane_progress
    # each lane's rounds done and why it stopped.
    ckpt_path: Path | None = None
    stages: set[str] = set()
    lane_progress: dict[str, dict] = {}
    live_lanes: dict[str, list[Finding]] = {}
    context_text: str | None = None
    usage_sessions: list = []
    ckpt_lock = threading.Lock()
    if resume_payload is not None:
        ckpt_path = args.resume_run
        status = resume_payload["_meta"]["status"]
        stages = set(status.get("stages", []))
        lane_progress = {
            k: dict(v) for k, v in status.get("lanes_progress", {}).items()
        }
        live_lanes = {
            k: [Finding(**f) for f in v]
            for k, v in (resume_payload.get("lanes") or {}).items()
        }
        context_text = resume_payload.get("context")
        usage_sessions = [
            *resume_payload["_meta"].get("usage_sessions", []),
            resume_payload["_meta"].get("usage"),
        ]
        if codebase_sha256 != resume_payload["_meta"].get("codebase_sha256"):
            print(
                "warning: the code under the target changed since the checkpoint; "
                "the remaining stages see different code than the finished ones."
            )
    elif specialist_rounds is not None:
        ckpt_path = _new_run_path()

    def checkpoint(complete: bool = False, agent_label: str | None = None) -> None:
        if ckpt_path is None:
            return
        with ckpt_lock:
            _save_run(
                findings,
                target,
                len(codebase),
                agent_label
                or f"zeus.orchestrator.run_specialists_parallel ({specialist_rounds} "
                f"rounds/lane, patience {patience}) + judge [checkpoint]",
                lang,
                trim,
                codebase_sha256,
                lanes=lanes if lanes is not None else dict(live_lanes),
                full_judge=args.full_judge,
                triage=verdicts,
                scope=program_scope,
                judge_decisions=judge_decisions,
                fork=fork_view,
                coverage=gaps,
                path=ckpt_path,
                status={
                    "complete": complete,
                    "stages": sorted(stages),
                    "lanes_progress": lane_progress,
                    "args": {
                        "rounds": specialist_rounds,
                        "patience": patience,
                        "upstream": args.upstream,
                        "coverage": str(args.coverage) if args.coverage else None,
                        "full_judge": args.full_judge,
                        "no_chain": args.no_chain,
                        "no_triage": args.no_triage,
                        "scope": args.scope_ref,
                    },
                },
                context=context_text,
                usage_sessions=[u for u in usage_sessions if u] or None,
            )

    def pause_or_wait(stage: str, err: Exception) -> None:
        """The usage limit stopped `stage`: with --wait, sleep until the window
        resets and return so the caller retries; otherwise save the checkpoint,
        say how to resume, and exit."""
        if args.wait:
            print(f"[usage limit before {stage}: {err}]")
            _wait_for_reset()
            return
        checkpoint()
        print(
            f"\n[paused before {stage} - usage limit: {err}]\n"
            f"Everything done so far is saved in {ckpt_path}.\n"
            f"Usage: {llm.budget_line()}\n"
            f"Resume once the window resets:\n  uv run zeus --resume {ckpt_path}\n"
            "(add --wait to sleep until the reset and carry on automatically)"
        )
        print()
        print(llm.format_usage())
        sys.exit(0)

    # Pre-judge lane findings, saved with the run so it can be re-judged.
    lanes: dict[str, list[Finding]] | None = None
    # What the judge did with each lane finding (see judge._decisions_report).
    judge_decisions: list[dict] | None = None

    try:
        if rejudge is not None:
            lanes = saved_lanes
            pooled_count = sum(len(lane) for lane in lanes.values())
            print(f"Loaded {len(codebase):,} chars.")
            print(
                f"Re-judging {pooled_count} lane finding(s) from {rejudge} with "
                f"judge={llm.ROLE_MODELS['judge']} (original judge: "
                f"{saved_meta.get('models', {}).get('judge', 'unknown')})...\n"
            )
            # A re-judge keeps reading the whole codebase, as before the
            # cited-files judge existed; only --specialists runs are scoped.
            findings, judge_decisions = judge_findings(
                lanes, codebase, full_codebase=True
            )
            _print_judge_decisions(judge_decisions, len(findings))
        elif triage_run is not None:
            # No hunting, no judging: triage below runs on the judged findings
            # the saved run already has. Its lanes (if any) are carried over,
            # so the triaged run can still be re-judged.
            findings, lanes = saved_findings, saved_lanes
            print(f"Loaded {len(codebase):,} chars.")
            print(
                f"Triaging the {len(findings)} judged finding(s) saved in "
                f"{triage_run}...\n"
            )
        elif specialist_rounds is not None:
            print(f"Loaded {len(codebase):,} chars.")
            if "context" in stages and context_text:
                context = context_text
                print(
                    f"Context restored from the checkpoint ({len(context):,} chars).\n"
                )
            else:
                print("Building protocol context (Module 2's build_context)...")
                while True:
                    try:
                        context = build_context(codebase)
                        break
                    except llm.UsageLimitError as err:
                        pause_or_wait("the context summary", err)
                context_text = context
                stages.add("context")
                checkpoint()
                print(f"Context built ({len(context):,} chars).")
                print(f"Usage: {llm.budget_line()}\n")
                if any(
                    (w.get("utilization") or 0) >= 0.8
                    for w in llm.rate_limits().values()
                ):
                    print(
                        "warning: a usage window is already 80%+ full; the run will "
                        f"probably pause partway (at {llm.PAUSE_AT:.0%}) - "
                        "it can be resumed with --resume.\n"
                    )
            if "lanes" in stages:
                findings_by_lane = live_lanes
                print(
                    "Lanes restored from the checkpoint: "
                    + ", ".join(f"{k} {len(v)}" for k, v in live_lanes.items())
                    + "\n"
                )
            else:
                n_specialists = len(specialists_for(lang))
                print(
                    f"Fanning out {n_specialists} {lang} specialist(s) + the general "
                    f"hunter, {specialist_rounds} round(s) each (Module 3's "
                    "run_specialists_parallel)..."
                )
                print("Each lane prints a line per round as it finishes.\n")
                lane_resume = {
                    k: {"findings": live_lanes.get(k, []), **st}
                    for k, st in lane_progress.items()
                } or None

                def on_round(key: str, found: list[Finding], state: dict) -> None:
                    # state IS lane_progress[key] (shared with the lane's loop,
                    # which keeps updating it), so only the findings are copied.
                    live_lanes[key] = list(found)
                    checkpoint()

                while True:
                    findings_by_lane = run_specialists_parallel(
                        (gaps.note + "\n" if gaps else "")
                        + (fork_view.blob if fork_view else codebase),
                        context,
                        lang,
                        rounds=specialist_rounds,
                        patience=patience,
                        resume=lane_resume,
                        progress=lane_progress,
                        on_round=on_round,
                    )
                    live_lanes.update(findings_by_lane)
                    cut = [
                        k
                        for k, st in lane_progress.items()
                        if st.get("stopped") == "limit"
                    ]
                    if not cut:
                        break
                    lane_resume = {
                        k: {"findings": live_lanes.get(k, []), **st}
                        for k, st in lane_progress.items()
                    }
                    pause_or_wait(
                        f"lane(s) {', '.join(cut)} finish",
                        llm.UsageLimitError(llm.budget_line()),
                    )
                stages.add("lanes")
                checkpoint()
            lanes = findings_by_lane
            if "judge" in stages:
                findings = [Finding(**f) for f in resume_payload.get("findings", [])]
                judge_decisions = resume_payload.get("judge_decisions")
                print(
                    f"Judged findings restored from the checkpoint: {len(findings)}.\n"
                )
            else:
                print(
                    "\nReconciling pooled findings with the judge (Module 3's "
                    "judge_findings)...\n"
                )
                while True:
                    try:
                        findings, judge_decisions = judge_findings(
                            findings_by_lane, codebase, full_codebase=args.full_judge
                        )
                        break
                    except llm.UsageLimitError as err:
                        pause_or_wait("the judge", err)
                _print_judge_decisions(judge_decisions, len(findings))
                stages.add("judge")
                checkpoint()
        elif loop_rounds is not None:
            print(f"Loaded {len(codebase):,} chars.")
            print("Building protocol context (Module 2's build_context)...\n")
            context = build_context(codebase)
            print(f"Running find_bugs_loop for {loop_rounds} round(s)...\n")
            findings = find_bugs_loop(
                codebase, context, rounds=loop_rounds, patience=patience
            )
        elif use_context:
            print(f"Loaded {len(codebase):,} chars.")
            print("Building protocol context (Module 2's build_context)...\n")
            context = build_context(codebase)
            print("Asking the context-aware agent...\n")
            findings = find_bugs_with_context(codebase, context)
        else:
            print(f"Loaded {len(codebase):,} chars. Asking the agent...\n")
            findings = find_bugs(codebase)
    except llm.UsageLimitError as err:
        # The limit was hit while building context or in a single-shot hunt —
        # before any findings existed to keep — or during a re-judge, whose
        # lane findings are still safe in the run file. Exit cleanly with a
        # readable message (and the usage summary) instead of a traceback.
        if rejudge is not None:
            hint = (
                f"The lane findings are still in {rejudge}; re-run --rejudge "
                "after your quota resets."
            )
        else:
            hint = (
                "The usage limit was hit before any findings were gathered. "
                "Retry after your quota resets, or run with fewer rounds."
            )
        print(f"\nerror: {err}\n{hint}", file=sys.stderr)
        print()
        print(llm.format_usage())
        sys.exit(1)

    # A label for the saved run's _meta, mirroring the mode that produced it.
    if triage_run is not None:
        agent = f"zeus.triage.triage_findings (triage of {triage_run.name})"
    elif rejudge is not None:
        agent = f"zeus.judge.judge_findings (re-judge of {rejudge.name})"
    elif specialist_rounds is not None:
        agent = (
            f"zeus.orchestrator.run_specialists_parallel ({specialist_rounds} "
            f"rounds/lane, patience {patience}) + judge"
        )
    elif loop_rounds is not None:
        agent = f"zeus.agent.find_bugs_loop ({loop_rounds} rounds, patience {patience})"
    elif use_context:
        agent = "zeus.agent.find_bugs_with_context"
    else:
        agent = "zeus.agent.find_bugs (single call)"
    if judge_skipped:
        agent += " [JUDGE SKIPPED: usage limit — raw pooled findings, may contain duplicates]"

    # Chaining: judged findings that combine into a more severe one (see
    # zeus/chain.py). Wherever a judge ran this run; a skipped judge leaves raw
    # pooled findings, which aren't worth combining until they're reconciled.
    if (
        not args.no_chain
        and not judge_skipped
        and len(findings) >= 2
        and (specialist_rounds is not None or rejudge is not None)
        and "chain" not in stages
    ):
        print(
            f"Looking for chains among {len(findings)} finding(s) "
            f"(chain={llm.ROLE_MODELS['chain']})..."
        )
        while True:
            try:
                chains = chain_findings(findings, codebase)
                break
            except llm.UsageLimitError as err:
                if ckpt_path is None:
                    print(f"[usage limit hit at the chain pass — skipping it] {err}")
                    chains = []
                    break
                pause_or_wait("the chain pass", err)
        for c in chains:
            print(
                f"  [chain] {c.severity.upper()} {c.title[:80]} = {' + '.join(c.combines)}"
            )
        print(f"[chain] {len(chains)} combination(s) found\n")
        findings += chains
        agent += " + chain"
    if ckpt_path is not None and "chain" not in stages:
        stages.add("chain")
        checkpoint()

    # Sort worst-first so the scariest thing is at the top.
    findings.sort(key=lambda f: _SEVERITY_RANK.get(f.severity, 99))

    # Triage: after the judge (real or not?) comes "would a bounty pay for
    # it?". It runs wherever a judge ran - --specialists, --rejudge - and is
    # the whole point of --triage. Not after a skipped judge: raw pooled lane
    # findings aren't worth a whole-codebase call until they're reconciled.
    triage_on = not args.no_triage and not judge_skipped
    if (
        triage_on
        and findings
        and (specialist_rounds is not None or source_run is not None)
    ):
        print(
            f"Triaging {len(findings)} finding(s) for bounty-worthiness "
            f"(triage={llm.ROLE_MODELS['triage']}"
            f"{', scope: ' + program_scope.name if program_scope else ''})...\n"
        )
        while True:
            try:
                verdicts = triage_findings(findings, codebase, rules)
                break
            except llm.UsageLimitError as err:
                if ckpt_path is None:
                    print(
                        f"[usage limit hit at triage — showing findings untriaged] {err}\n"
                    )
                    break
                pause_or_wait("triage", err)
        if verdicts is not None:
            agent += " + triage" if triage_run is None else ""
            # REPORT first, then DOWNGRADE, then DROP, untriaged last; within
            # each, by the severity triage assigned.
            pairs = sorted(
                zip(findings, verdicts, strict=True),
                key=lambda p: (
                    _VERDICT_RANK[p[1].verdict] if p[1] else len(_VERDICT_RANK),
                    _TRIAGE_SEVERITY_RANK[p[1].severity] if p[1] else 99,
                ),
            )
            findings = [f for f, _ in pairs]
            verdicts = [v for _, v in pairs]

    if not findings:
        print("No findings returned.")
    else:
        print(f"=== {len(findings)} finding(s) ===")
        if verdicts is not None:
            counts = {name: 0 for name in _VERDICT_RANK}
            for v in verdicts:
                if v is not None:
                    counts[v.verdict] += 1
            untriaged = sum(v is None for v in verdicts)
            summary = ", ".join(f"{n} {name}" for name, n in counts.items())
            print(
                f"triage: {summary}" + (f", {untriaged} untriaged" if untriaged else "")
            )
        for i, finding in enumerate(findings, start=1):
            _print_finding(i, finding, verdicts[i - 1] if verdicts else None)

    # --save writes the findings (even an empty list) to target/runs/ so you can
    # score your own run against target/GROUND_TRUTH.md, as Step 3 describes.
    # A judge-skipped run auto-saves even without --save: the whole point of the
    # fallback is not to lose the work, so the findings always land on disk.
    if ckpt_path is not None:
        stages.update({"context", "lanes", "judge", "chain", "triage"})
        checkpoint(complete=True, agent_label=agent)
        if save:
            print(f"\nSaved {len(findings)} finding(s) to {ckpt_path}")
        else:
            ckpt_path.unlink(missing_ok=True)
            print("\n(--no-save: the run's file was deleted)")
    elif save or judge_skipped:
        path = _save_run(
            findings,
            target,
            len(codebase),
            agent,
            lang,
            trim,
            codebase_sha256,
            lanes=lanes,
            rejudged_from=rejudge,
            full_judge=args.full_judge or rejudge is not None,
            triage=verdicts,
            scope=program_scope,
            triaged_from=triage_run,
            judge_decisions=judge_decisions,
            fork=fork_view,
            coverage=gaps,
        )
        if judge_skipped and not save:
            print(
                f"\n[auto-saved {len(findings)} un-reconciled finding(s) to {path} "
                "so the usage limit did not cost you the run]"
            )
        else:
            print(f"\nSaved {len(findings)} finding(s) to {path}")

    # Always close with what this run actually cost, in tokens.
    print()
    print(llm.format_usage())


if __name__ == "__main__":
    main()
