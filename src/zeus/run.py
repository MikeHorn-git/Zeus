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

--save on a --specialists run also stores each lane's findings from before the
judge. --rejudge reloads them (with the same target, language and trimming)
and runs only the judge, so two judge models can be compared on exactly the
same input; add --save to keep the new verdict.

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
import sys
from datetime import UTC, datetime
from pathlib import Path

from . import llm
from .agent import find_bugs, find_bugs_loop, find_bugs_with_context
from .codebase import load_codebase
from .context import build_context
from .judge import judge_findings
from .orchestrator import run_specialists_parallel
from .schema import Finding
from .specialists import specialists_for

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
RUNS_DIR = _REPO_ROOT / "target" / "runs"

# Order severities worst-first when we print.
_SEVERITY_RANK = {"critical": 0, "high": 1, "medium": 2, "low": 3}

# Default round count for --loop when no number follows it. Matches the
# 5-round sequences Module 2 measured in zeus/agent.py's find_bugs_loop.
_DEFAULT_LOOP_ROUNDS = 5

# Default per-lane round count for --specialists when no number follows it.
# 10 is the setup Module 3's published numbers were measured with.
_DEFAULT_SPECIALIST_ROUNDS = 10

# Default early-stop patience for every loop (--loop and each --specialists
# lane): stop once this many rounds in a row add nothing new. 0 disables it.
_DEFAULT_PATIENCE = 2


def _parse_args(
    argv: list[str],
) -> tuple[
    Path, str | None, bool, bool, int | None, int | None, int, bool, Path | None, bool
]:
    """Parse the CLI's tiny surface: an optional target path, the required
    language flag, plus Module 2's and Module 3's opt-in flags.

    Kept as plain argv scanning rather than argparse — this mirrors the rest
    of the harness's philosophy of a few readable lines over a dependency.

    The language flag (--solidity or --rust) is required and mutually
    exclusive: it decides which files load_codebase reads AND which specialists
    fan out, so exactly one language runs per invocation. main() enforces
    presence and exclusivity.

    Returns:
        (target, lang, lang_conflict, use_context, loop_rounds,
        specialist_rounds, patience, trim, rejudge, save). rejudge is the
        saved run file passed to --rejudge, or None. patience is the early-stop
        patience for every loop (--patience N, default _DEFAULT_PATIENCE;
        0 disables early stopping). trim is False if --no-trim was passed
        (send test code, plain comments and blank lines too). lang is the canonical language ("solidity" or
        "rust") or None if no language flag was passed; lang_conflict is True if
        both languages were requested. loop_rounds is None unless --loop was
        passed, in which case it is the round count (default
        _DEFAULT_LOOP_ROUNDS). --loop implies context, same as find_bugs_loop's
        own signature requires. specialist_rounds is None unless --specialists
        was passed, in which case it is the per-lane round count (default
        _DEFAULT_SPECIALIST_ROUNDS); it implies context too, same reasoning.
        save is True if --save was passed, which writes the findings to
        target/runs/ as JSON (see _save_run).
    """
    target = DEFAULT_TARGET
    lang: str | None = None
    lang_conflict = False
    use_context = False
    loop_rounds: int | None = None
    specialist_rounds: int | None = None
    patience = _DEFAULT_PATIENCE
    trim = True
    rejudge: Path | None = None
    save = False

    def _choose_lang(chosen: str) -> None:
        nonlocal lang, lang_conflict
        if lang is not None and lang != chosen:
            lang_conflict = True
        lang = chosen

    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--solidity":
            _choose_lang("solidity")
        elif arg == "--rust":
            _choose_lang("rust")
        elif arg == "--context":
            use_context = True
        elif arg == "--save":
            save = True
        elif arg == "--no-trim":
            trim = False
        elif arg == "--rejudge":
            if i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                i += 1
                rejudge = Path(argv[i])
            else:
                print(
                    "error: --rejudge needs a saved run file, e.g. "
                    "--rejudge target/runs/run-20261112T101500Z.json",
                    file=sys.stderr,
                )
                sys.exit(2)
        elif arg == "--loop":
            loop_rounds = _DEFAULT_LOOP_ROUNDS
            # An optional following integer sets the round count: `--loop 3`.
            if i + 1 < len(argv) and argv[i + 1].isdigit():
                i += 1
                loop_rounds = int(argv[i])
        elif arg == "--patience":
            # Unlike --loop/--specialists the number is required: a bare
            # --patience has no sensible meaning.
            if i + 1 < len(argv) and argv[i + 1].isdigit():
                i += 1
                patience = int(argv[i])
            else:
                print(
                    "error: --patience needs a number, e.g. --patience 2 "
                    "(0 disables early stopping).",
                    file=sys.stderr,
                )
                sys.exit(2)
        elif arg == "--specialists":
            specialist_rounds = _DEFAULT_SPECIALIST_ROUNDS
            # Same optional-integer shape as --loop: `--specialists 5`.
            if i + 1 < len(argv) and argv[i + 1].isdigit():
                i += 1
                specialist_rounds = int(argv[i])
        else:
            target = Path(arg)
        i += 1

    return (
        target,
        lang,
        lang_conflict,
        use_context,
        loop_rounds,
        specialist_rounds,
        patience,
        trim,
        rejudge,
        save,
    )


def _print_finding(index: int, finding: Finding) -> None:
    """Pretty-print one finding as a readable block."""
    print(f"\n[{index}] {finding.severity.upper()}  —  {finding.title}")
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
) -> Path:
    """Write the findings to target/runs/ as JSON, matching the shape of the
    course's shipped example runs (a _meta block plus a findings array).

    For a --specialists (or --rejudge) run, `lanes` holds each lane's raw
    findings from BEFORE the judge, saved under "lanes" so --rejudge can run
    another judge over exactly the same input. codebase_sha256 fingerprints
    the exact blob the judge saw, so a re-judge can tell if the code changed.

    The filename is timestamped so it never clobbers run-1.json..run-4.json.
    Returns the path written, so the caller can print it.
    """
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
    }
    if rejudged_from is not None:
        meta["rejudged_from"] = str(rejudged_from)
    payload: dict = {
        "_meta": meta,
        "findings": [f.model_dump() for f in findings],
    }
    if lanes is not None:
        payload["lanes"] = {
            key: [f.model_dump() for f in lane] for key, lane in lanes.items()
        }
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path


def _load_saved_lanes(path: Path) -> tuple[dict, dict[str, list[Finding]]]:
    """Read a saved run's _meta and its pre-judge lane findings, for --rejudge.

    Exits with a one-line error (not a traceback) if the file is missing or
    has no saved lanes - only --specialists runs saved after lanes were added
    to the format carry them.
    """
    try:
        payload = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as err:
        print(f"error: cannot read run file {path}: {err}", file=sys.stderr)
        sys.exit(2)
    if "lanes" not in payload:
        print(
            f"error: {path} has no saved lane findings. Only --specialists runs "
            "made with --save (or auto-saved after a usage limit) carry them.",
            file=sys.stderr,
        )
        sys.exit(2)
    lanes = {
        key: [Finding(**item) for item in items]
        for key, items in payload["lanes"].items()
    }
    return payload["_meta"], lanes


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
    (
        target,
        lang,
        lang_conflict,
        use_context,
        loop_rounds,
        specialist_rounds,
        patience,
        trim,
        rejudge,
        save,
    ) = _parse_args(sys.argv[1:])

    # --rejudge runs only the judge, over the lane findings a previous run
    # saved. Target, language and trimming come from that run, so the judge
    # sees the same code the original judge saw.
    saved_meta: dict = {}
    saved_lanes: dict[str, list[Finding]] = {}
    if rejudge is not None:
        if specialist_rounds is not None or loop_rounds is not None or use_context:
            print(
                "error: --rejudge only re-runs the judge; drop --specialists, "
                "--loop and --context.",
                file=sys.stderr,
            )
            sys.exit(2)
        saved_meta, saved_lanes = _load_saved_lanes(rejudge)
        if lang is not None and lang != saved_meta["lang"]:
            print(
                f"error: {rejudge} is a {saved_meta['lang']} run; drop --{lang}.",
                file=sys.stderr,
            )
            sys.exit(2)
        lang = saved_meta["lang"]
        target = Path(saved_meta["target"])
        trim = saved_meta.get("trimmed", True)

    # The language flag is required and exclusive: it picks both the files to
    # load and the specialists to run, so a run is always exactly one language.
    if lang_conflict:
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
    trimming = (
        "trimming test code, plain comments, blank lines" if trim else "untrimmed"
    )
    print(f"Loading {lang} codebase from: {target} ({trimming})")
    codebase = load_codebase(str(target), lang, trim=trim)
    codebase_sha256 = hashlib.sha256(codebase.encode("utf-8")).hexdigest()
    if rejudge is not None and codebase_sha256 != saved_meta.get("codebase_sha256"):
        print(
            "warning: the code under the target changed since that run, so this "
            "judge sees different code than the original judge did."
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
    # Pre-judge lane findings, saved with the run so it can be re-judged.
    lanes: dict[str, list[Finding]] | None = None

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
            findings = judge_findings(lanes, codebase)
        elif specialist_rounds is not None:
            print(f"Loaded {len(codebase):,} chars.")
            print("Building protocol context (Module 2's build_context)...")
            context = build_context(codebase)
            print(f"Context built ({len(context):,} chars).\n")
            n_specialists = len(specialists_for(lang))
            print(
                f"Fanning out {n_specialists} {lang} specialist(s) + the general "
                f"hunter, {specialist_rounds} round(s) each (Module 3's "
                "run_specialists_parallel)..."
            )
            print(
                "Each specialist prints a line per round; the general hunter "
                "reports once, when it finishes.\n"
            )
            findings_by_lane = run_specialists_parallel(
                codebase, context, lang, rounds=specialist_rounds, patience=patience
            )
            lanes = findings_by_lane
            # The raw, un-reconciled pool from every lane. This is the safety
            # net: if the judge can't run, these are what we keep rather than
            # losing the whole run's work.
            pooled = [f for lane in findings_by_lane.values() for f in lane]
            print(
                "\nReconciling pooled findings with the judge (Module 3's "
                "judge_findings)...\n"
            )
            try:
                findings = judge_findings(findings_by_lane, codebase)
            except llm.UsageLimitError as err:
                # The lanes already ran; only the judge hit the limit. Keep the
                # pooled findings (lightly de-duped) instead of crashing and
                # discarding ~everything the lanes found.
                judge_skipped = True
                findings = _dedup(pooled)
                print(
                    f"[usage limit hit at the judge step — skipping reconciliation "
                    f"and keeping {len(findings)} raw finding(s) from the lanes "
                    f"(may contain duplicates the judge would have merged)]\n{err}\n"
                )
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
    if rejudge is not None:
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

    # Sort worst-first so the scariest thing is at the top.
    findings.sort(key=lambda f: _SEVERITY_RANK.get(f.severity, 99))

    if not findings:
        print("No findings returned.")
    else:
        print(f"=== {len(findings)} finding(s) ===")
        for i, finding in enumerate(findings, start=1):
            _print_finding(i, finding)

    # --save writes the findings (even an empty list) to target/runs/ so you can
    # score your own run against target/GROUND_TRUTH.md, as Step 3 describes.
    # A judge-skipped run auto-saves even without --save: the whole point of the
    # fallback is not to lose the work, so the findings always land on disk.
    if save or judge_skipped:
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
