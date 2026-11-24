"""Coverage gaps: point the hunting lanes at code the project's tests never run.

Bugs survive most often where nobody exercised the code. Given an lcov report
(`--coverage FILE` in run.py; `forge coverage --report lcov` writes one, as do
`cargo llvm-cov --lcov` and most JS tooling), this module lists, per audited
file:

- functions no test ever calls - state-changing ones only: an untested `view`
  or `pure` getter is rarely where the money is;
- branches no test ever takes, inside functions the tests do call (the `else`
  or failure path of a check that only ever ran one way).

The list goes at the top of the lanes' codebase as a short note, so it costs a
few hundred tokens and no extra model call. Line numbers are the file's own,
matching the `N:` numbering of the codebase. A report whose function lines
don't match the current source (taken on an older commit) is flagged rather
than trusted.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

# Most entries listed per kind before the rest are summed up as a count, to
# keep the note short on badly tested codebases.
_MAX_FUNCTIONS = 60
_MAX_BRANCH_LINES = 60

_VIEW = re.compile(r"\b(view|pure)\b")


class CoverageError(ValueError):
    """The coverage report can't be read or matches none of the audited files."""


@dataclass
class _FileCov:
    functions: dict[str, tuple[int, int]] = field(
        default_factory=dict
    )  # name -> (line, hits)
    untaken: set[int] = field(default_factory=set)  # lines with a branch never taken


@dataclass
class CoverageGaps:
    """What the report says about the audited files, and the lanes' note."""

    report: str
    note: str = ""
    untested_functions: dict[str, list[tuple[str, int]]] = field(default_factory=dict)
    untaken_branches: dict[str, list[int]] = field(default_factory=dict)
    matched_files: int = 0
    # Files whose report data no longer matches the source (an older commit):
    # their line numbers can't be trusted, so they are left out.
    stale_files: list[str] = field(default_factory=list)

    def summary(self) -> dict:
        """Plain data for the saved run's _meta."""
        return {
            "report": self.report,
            "matched_files": self.matched_files,
            "untested_functions": {
                f: [n for n, _ in v] for f, v in self.untested_functions.items()
            },
            "untaken_branches": self.untaken_branches,
            "stale_files": self.stale_files,
        }


def _parse_lcov(text: str) -> dict[str, _FileCov]:
    """{source path as written in the report: its function and branch data}."""
    files: dict[str, _FileCov] = {}
    cur: _FileCov | None = None
    lines_of: dict[str, int] = {}
    for raw in text.splitlines():
        tag, _, value = raw.partition(":")
        if tag == "SF":
            cur = files.setdefault(value.strip(), _FileCov())
            lines_of = {}
        elif cur is None:
            continue
        elif tag == "FN":
            line, _, name = value.partition(",")
            lines_of[name] = int(line)
            cur.functions.setdefault(name, (int(line), 0))
        elif tag == "FNDA":
            hits, _, name = value.partition(",")
            line = lines_of.get(name, cur.functions.get(name, (0, 0))[0])
            cur.functions[name] = (
                line,
                cur.functions.get(name, (line, 0))[1] + int(hits),
            )
        elif tag == "BRDA":
            parts = value.split(",")
            if len(parts) == 4 and parts[3] in ("-", "0"):
                cur.untaken.add(int(parts[0]))
        elif tag == "end_of_record":
            cur = None
    return files


def _match(report_paths: list[str], rel: str) -> str | None:
    """The report path for an audited file: the one ending in its relative path."""
    hits = [p for p in report_paths if p == rel or p.endswith("/" + rel)]
    return min(hits, key=len) if hits else None


_DECL = re.compile(r"\b(function|modifier|constructor|fallback|receive|fn)\b")

# How far above the reported line a declaration may start. Forge reports a
# function at its `function` line; Hardhat's solidity-coverage reports a
# multi-line signature at the line that opens the body (`) external {`).
_MAX_SIGNATURE_LINES = 20


def _declaration(source_lines: list[str], line: int) -> tuple[int, str]:
    """A function's declaration line and text, from the line a report gives.

    Walks back from `line` to the nearest declaration keyword, then reads the
    declaration up to its opening brace. Returns (0, "") if there is none, or
    if `line` falls past the signature, inside a body.
    """
    if not 0 < line <= len(source_lines):
        return 0, ""
    for start in range(line, max(0, line - _MAX_SIGNATURE_LINES), -1):
        if _DECL.search(source_lines[start - 1]):
            break
    else:
        return 0, ""
    # The reported line must still be part of the signature: a body opened
    # before it means the line is inside the function, so the file has moved.
    if any("{" in s or ";" in s for s in source_lines[start - 1 : line - 1]):
        return 0, ""
    text = []
    for s in source_lines[start - 1 : max(line, start + 7)]:
        text.append(s)
        if "{" in s or ";" in s:
            break
    return start, " ".join(text)


def find_gaps(report: Path, target: Path, files: list[str]) -> CoverageGaps:
    """Read an lcov report and list the untested code in the audited files.

    Args:
        report: the lcov file.
        target: the audited directory.
        files: the audited files' paths relative to `target` (the codebase's
            `// FILE:` markers).

    Raises:
        CoverageError: if the report can't be read or covers none of `files`.
    """
    try:
        data = _parse_lcov(report.read_text(encoding="utf-8", errors="replace"))
    except OSError as err:
        raise CoverageError(f"Cannot read coverage report {report}: {err}") from err
    gaps = CoverageGaps(report=str(report))
    report_paths = list(data)

    for rel in files:
        path = _match(report_paths, rel)
        if path is None:
            continue
        gaps.matched_files += 1
        cov = data[path]
        source = (
            (target / rel).read_text(encoding="utf-8", errors="replace").splitlines()
        )
        # If the report's line for any function doesn't hold that function, the
        # file changed since the report was made: every line number in it -
        # branches too - is off, so the whole file is skipped.
        decls = {
            name: _declaration(source, line)
            for name, (line, _) in cov.functions.items()
        }
        if any(
            not start or name.rsplit(".", 1)[-1] not in text
            for name, (start, text) in decls.items()
        ):
            gaps.stale_files.append(rel)
            continue
        untested, tested_ranges = [], []
        for name, (line, hits) in sorted(
            cov.functions.items(), key=lambda kv: kv[1][0]
        ):
            start, text = decls[name]
            # An unnamed function in lcov ("Contract.") is the fallback.
            short = name.rsplit(".", 1)[-1] or "fallback"
            if hits:
                tested_ranges.append(line)
            # Modifiers are checks, not entry points; view/pure rarely matter.
            elif not _VIEW.search(text) and not re.search(r"\bmodifier\b", text):
                untested.append((short, start))
        if untested:
            gaps.untested_functions[rel] = untested
        # A branch counts only inside a tested function: in an untested one the
        # whole function is already listed.
        tested_starts = sorted(tested_ranges)
        all_starts = sorted(line for line, _ in cov.functions.values())
        branches = []
        for b in sorted(cov.untaken):
            owner = max((s for s in all_starts if s <= b), default=None)
            if owner is not None and owner in tested_starts:
                branches.append(b)
        if branches:
            gaps.untaken_branches[rel] = branches

    if gaps.matched_files == 0:
        raise CoverageError(
            f"Coverage report {report} covers none of the audited files (its paths "
            f"look like {report_paths[0] if report_paths else 'nothing'})."
        )
    gaps.note = _note(gaps, report.name)
    return gaps


def _note(gaps: CoverageGaps, report_name: str) -> str:
    """The short block the lanes read at the top of the codebase."""
    lines = [
        (
            f"// TEST COVERAGE GAPS (from {report_name}): the project's own tests "
            "never run the code below."
        ),
        (
            "// Bugs survive most often in untested code - give it extra attention, "
            "but keep reviewing the rest."
        ),
    ]
    if gaps.stale_files:
        stale = ", ".join(gaps.stale_files)
        lines.append(f"// (Left out, the report is older than the code: {stale}.)")
    shown = 0
    if gaps.untested_functions:
        lines.append("// State-changing functions no test calls:")
        for rel, fns in gaps.untested_functions.items():
            room = _MAX_FUNCTIONS - shown
            if room <= 0:
                break
            listed = ", ".join(f"{n} (L{line})" for n, line in fns[:room])
            lines.append(f"//   {rel}: {listed}")
            shown += min(len(fns), room)
        total = sum(len(v) for v in gaps.untested_functions.values())
        if total > shown:
            lines.append(f"//   ... and {total - shown} more")
    shown = 0
    if gaps.untaken_branches:
        lines.append("// Branches no test takes, inside functions the tests do call:")
        for rel, bs in gaps.untaken_branches.items():
            room = _MAX_BRANCH_LINES - shown
            if room <= 0:
                break
            lines.append(f"//   {rel}: " + ", ".join(f"L{b}" for b in bs[:room]))
            shown += min(len(bs), room)
        total = sum(len(v) for v in gaps.untaken_branches.values())
        if total > shown:
            lines.append(f"//   ... and {total - shown} more")
    if len(lines) == 2:
        lines.append("// (none: every state-changing function and branch is exercised)")
    return "\n".join(lines) + "\n"
