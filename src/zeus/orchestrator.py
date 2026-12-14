"""Module 3: fan out the specialists — plus the general hunter — in parallel,
each one looped.

This file is pure plumbing, not reasoning. The reasoning lives in each
specialist's own prompt (see `zeus/specialists.py`) — a focused lens on one
vulnerability class, run over the same codebase and context every other lane
sees. What this file adds is the fan-out itself: running all six specialists
AND Module 2's context-aware general hunter concurrently, in the same batch,
rather than one after another. The general hunter rides along as a seventh,
unfocused lane — broad instead of specialized — so its findings feed into the
judge alongside the specialists' instead of being treated as a separate,
earlier stage. That is also why this fan-out buys the specialists their
parallelism for free: six extra focused lenses, same wall-clock time as
running the general hunter alone, because all seven calls are in flight
together, not seven calls stacked in sequence after the general hunter
finishes.

Every lane is looped, not single-shot: each specialist runs through
`specialists.run_specialist_loop` (Module 2's self-excluding loop, applied
per specialist) and the general hunter runs through `agent.find_bugs_loop`
(the same loop Module 2 shipped) instead of a single context-aware pass. The
seven lanes still run concurrently with each other - only each lane's own
`rounds` passes are sequential within that lane, exactly mirroring how
Module 2's loop worked before any specialists existed.

The LLM calls in `zeus/llm.py` are synchronous (no async/await, by design —
see llm.py's own docstring), but they are I/O-bound: the process spends its
time waiting on a network response, not on CPU. A ThreadPoolExecutor is the
right tool for that — real parallelism for I/O waits, no asyncio required.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed

from .agent import find_bugs_loop
from .schema import Finding
from .specialists import run_specialist_loop, specialists_for

# The general hunter's lane key, alongside the specialist keys from
# SPECIALISTS. Not a specialist itself — Module 2's existing broad,
# context-aware, looped pass — but it goes in the same pool/dict as one more
# named lane, so the judge reconciles across all seven rather than treating it
# separately.
GENERAL_HUNTER_KEY = "general_hunter"

# Default round count per lane - every lane (specialist or general) loops this
# many times unless told otherwise. 10, not Module 2's 5: this is the setup
# Module 3's published numbers were measured with (target/runs/m3-run-*.json,
# `rounds_per_lane: 10`), so running with no arguments reproduces them.
_DEFAULT_LANE_ROUNDS = 10


def run_specialists_parallel(
    codebase: str,
    context: str,
    lang: str,
    rounds: int = _DEFAULT_LANE_ROUNDS,
    patience: int = 2,
    resume: dict[str, dict] | None = None,
    progress: dict[str, dict] | None = None,
    on_round=None,
) -> dict[str, list[Finding]]:
    """Run the specialists for `lang` AND the general hunter concurrently, one
    batch, each one looped for `rounds` rounds internally.

    Only the specialists tagged for `lang` run (see specialists.specialists_for).
    Picking one language per run is the main token lever: a Rust run fans out
    just the Solana lens plus the general hunter instead of all six lenses, so
    you never pay to point a Solidity lens at Rust code or vice versa.

    Args:
        codebase: the concatenated source (see codebase.load_codebase), already
            loaded for this same `lang`.
        context: the output of context.build_context(codebase) — every lane,
            specialist or general, reasons over the same protocol context.
        lang: the canonical language name ("solidity" or "rust"); selects which
            specialists fan out.
        rounds: the most self-excluding rounds each lane runs internally
            (same meaning as find_bugs_loop's `rounds` - default 10, the
            setup Module 3 was measured with).
        patience: each lane stops early once this many rounds in a row add
            nothing new (0 disables) - see find_bugs_loop. Lanes stop
            independently: a dried-up lane quits while productive ones go on.

        resume: from a checkpoint (see run.py --resume), per lane key:
            {"findings": [Finding], "rounds_done": n, "stopped": reason}. A
            lane that finished (all rounds, or stopped for patience) is not
            rerun; any other lane continues from round rounds_done + 1.
        progress: filled per lane key with {"rounds_done", "stopped"}, where
            stopped is "done", "patience", "limit" (usage limit or pause) or
            "error" (the lane raised).
        on_round: called as on_round(key, findings, state) after every round
            of every lane, from the lanes' threads (for checkpoints).

    Returns:
        A dict mapping each lane's key to its list of Finding objects: the
        specialist keys for `lang`, plus GENERAL_HUNTER_KEY. Deliberately NOT
        flattened into one list — the judge needs to know which lens found what
        to reconcile them intelligently. A lane that fails contributes an empty
        list under its key rather than dropping out of the dict entirely, so the
        judge always sees every lane that ran.
    """
    findings_by_specialist: dict[str, list[Finding]] = {}
    progress = progress if progress is not None else {}
    resume = resume or {}

    lanes = specialists_for(lang)
    keys = [specialist["key"] for specialist in lanes] + [GENERAL_HUNTER_KEY]

    def finished(state: dict) -> bool:
        return state.get("stopped") == "patience" or (
            state.get("stopped") == "done" and state.get("rounds_done", 0) >= rounds
        )

    def lane_kwargs(key: str) -> dict:
        saved = resume.get(key, {})
        progress[key] = {
            "rounds_done": saved.get("rounds_done", 0),
            "stopped": saved.get("stopped", "done"),
        }
        return {
            "start_round": saved.get("rounds_done", 0) + 1,
            "prior": saved.get("findings", []),
            "progress": progress[key],
            "on_round": (
                (lambda found, state, key=key: on_round(key, found, state))
                if on_round
                else None
            ),
        }

    # One worker per lane — the language's specialists plus the general hunter,
    # each a long-lived thread (each runs `rounds` sequential calls, not one),
    # not a pool sized for reuse. Submitting the general hunter into this
    # SAME executor (rather than calling it before or after) is what keeps
    # the specialists' extra coverage from costing extra wall-clock time -
    # total fan-out time is bounded by the slowest lane's `rounds` calls, not
    # the sum of all lanes' calls.
    future_to_key = {}
    with ThreadPoolExecutor(max_workers=len(keys)) as executor:
        for key in keys:
            saved = resume.get(key)
            if saved and finished(saved):
                # Finished before the checkpoint: keep its findings, no calls.
                findings_by_specialist[key] = list(saved.get("findings", []))
                progress[key] = {
                    "rounds_done": saved.get("rounds_done", 0),
                    "stopped": saved.get("stopped"),
                }
                print(
                    f"  [{key}] already finished - {len(findings_by_specialist[key])} finding(s)"
                )
                continue
            if key == GENERAL_HUNTER_KEY:
                future = executor.submit(
                    find_bugs_loop,
                    codebase,
                    context,
                    rounds,
                    patience,
                    label=GENERAL_HUNTER_KEY,
                    **lane_kwargs(key),
                )
            else:
                future = executor.submit(
                    run_specialist_loop,
                    codebase,
                    context,
                    key,
                    rounds,
                    patience,
                    **lane_kwargs(key),
                )
            future_to_key[future] = key

        # as_completed, not submission order, so each lane announces itself
        # the moment it's done instead of waiting behind a slower one.
        for future in as_completed(future_to_key):
            key = future_to_key[future]
            try:
                findings_by_specialist[key] = future.result()
                print(
                    f"  [{key}] done - {len(findings_by_specialist[key])} finding(s)",
                    flush=True,
                )
            except Exception as err:  # noqa: BLE001
                # A single lane crashing (bad JSON, API error, whatever)
                # should not take down the other five. Say so and move on with
                # what it had before (or an empty list) — same "degrade, don't
                # crash" posture as the parse failures in agent.py. Marked
                # "error", so --resume reruns it.
                print(f"[lane '{key}' failed — continuing without it] {err}")
                findings_by_specialist[key] = list(
                    resume.get(key, {}).get("findings", [])
                )
                progress[key]["stopped"] = "error"

    return findings_by_specialist
