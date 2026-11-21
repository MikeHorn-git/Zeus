"""Fork-aware hunting: point the lanes at the code a fork changed.

Many audited protocols are forks (a Uniswap V2 AMM, a Compound market, a
Raydium pool) whose upstream code is already battle-tested. Bugs a fork adds
are most likely in what it changed - but every lane still reads the whole
codebase. Given the upstream (`--upstream URL[@ref]` in run.py), this module
compares the two and builds a smaller codebase for the hunting lanes:

- files identical to upstream (code-wise: comments and whitespace ignored)
  keep only their declarations - contracts, structs, state variables, events,
  function signatures - with function bodies dropped, so lanes still see the
  interfaces the changed code calls;
- in modified files every changed or added line is marked `N:+` (original line
  numbers kept, so file:line citations still match the file on disk);
- new files, with no upstream counterpart, are shown in full.

The judge and triage keep reading the full codebase, so verifying findings
against the code is unaffected. Renamed files are matched by content
(e.g. UniswapV2Pair.sol -> PancakePair.sol).
"""

import difflib
import hashlib
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from .codebase import _TEST_DIRS, LANG_GLOBS, split_files

# <repo>/target/cache/upstream - this file is <repo>/src/zeus/fork.py. target/
# is gitignored, so upstream checkouts never end up in a commit.
_CACHE_DIR = Path(__file__).resolve().parents[2] / "target" / "cache" / "upstream"

# A target file counts as a modified copy of an upstream file when at least
# this share of their code lines match; below it, the file is new.
_MIN_SIMILARITY = 0.5

# Function-like items whose bodies are dropped from identical files.
_BODY_ITEM = re.compile(r"\b(fn|function|constructor|modifier|receive|fallback)\b")
# A numbered blob line, "N: code" - or "N:+ code" once marked as changed.
_LINE = re.compile(r"^(\d+):(\+?) (.*)$")
# A top-level Solidity unit: contract, abstract contract, library, interface.
_UNIT = re.compile(r"^\s*(?:abstract\s+)?(contract|library|interface)\s+(\w+)")
_STRING = re.compile(r'"(?:\\.|[^"\\])*"')
_REF_SUFFIX = re.compile(r"^(?P<url>.+[/:].+)@(?P<ref>[^@/:]+)$")

_HEADER = """\
// FORK of {upstream}. This codebase is focused on what the fork changed:
// - files marked "identical to upstream" show only their declarations; their
//   function bodies are omitted because they match the upstream code.
// - in modified files, lines numbered "N:+" differ from upstream (changed or
//   added). Bugs the fork introduced are most likely there - but check how the
//   changes interact with the rest of the code, which is still shown.
// - files marked "new" have no upstream counterpart and are shown in full.
// - a contract or library identical to one shown earlier is replaced by a
//   one-line reference to it; one identical to an upstream contract shows only
//   its declarations (flattened files often inline the same libraries).
"""


class ForkError(ValueError):
    """The upstream can't be fetched or read."""


@dataclass
class ForkView:
    """The lanes' codebase for a fork, and how the target compares."""

    blob: str
    upstream: str
    identical: dict[str, str] = field(default_factory=dict)
    modified: dict[str, tuple[str, int]] = field(default_factory=dict)
    new: list[str] = field(default_factory=list)
    # Solidity units (contracts/libraries/interfaces) collapsed inside files:
    # duplicates of an earlier unit, and copies of an upstream unit.
    duplicate_units: int = 0
    upstream_units: int = 0

    def summary(self) -> dict:
        """Plain data for the saved run's _meta."""
        return {
            "upstream": self.upstream,
            "identical": self.identical,
            "modified": {
                t: {"upstream": u, "changed_lines": n}
                for t, (u, n) in self.modified.items()
            },
            "new": self.new,
            "duplicate_units": self.duplicate_units,
            "upstream_units": self.upstream_units,
            "lane_codebase_chars": len(self.blob),
        }


# --- Fetching the upstream ----------------------------------------------------


def _git(*args: str, cwd: Path | None = None) -> subprocess.CompletedProcess:
    # GIT_TERMINAL_PROMPT=0: a private or missing repo fails instead of
    # waiting for credentials on the terminal.
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def fetch_upstream(spec: str) -> tuple[Path, str]:
    """Check out the upstream named by --upstream and return (path, label).

    `spec` is a local directory, or a git URL with an optional `@ref` (tag,
    branch or commit). Clones are shallow where possible and cached under
    target/cache/upstream/, keyed by the spec, so a second run reuses them.
    The checkout is only ever read, never built or run.
    """
    local = Path(spec).expanduser()
    if local.is_dir():
        return local, str(local.resolve())

    m = _REF_SUFFIX.match(spec)
    url, ref = (m.group("url"), m.group("ref")) if m else (spec, None)
    dest = _CACHE_DIR / hashlib.sha1(spec.encode()).hexdigest()[:12]
    if not (dest / ".git").is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        args = ["clone", "--quiet", "--depth", "1"] + (["--branch", ref] if ref else [])
        proc = _git(*args, url, str(dest))
        if proc.returncode != 0 and ref:
            # --branch takes tags and branches only; a commit needs a full clone.
            proc = _git("clone", "--quiet", url, str(dest))
            if proc.returncode == 0:
                proc = _git("checkout", "--quiet", ref, cwd=dest)
        if proc.returncode != 0:
            raise ForkError(
                f"Could not fetch upstream {spec}: {proc.stderr.strip()[:300]}"
            )
    head = _git("rev-parse", "--short", "HEAD", cwd=dest).stdout.strip()
    return dest, f"{url}@{ref or head}"


# --- Comparing code -----------------------------------------------------------


def _code_lines(source: str) -> list[tuple[int, str]]:
    """(line number, normalized code) for the lines that carry code: comments,
    blank lines and whitespace differences don't make two files different, and
    neither do compiler-version and import lines - forks routinely bump
    `pragma solidity` or move imports, which would otherwise turn every copied
    file into a "modified" one."""
    out, in_block = [], False
    for number, line in enumerate(source.splitlines(), start=1):
        s = line.strip()
        if in_block:
            in_block = "*/" not in s
            continue
        if s.startswith("/*"):
            in_block = "*/" not in s
            continue
        if not s or s.startswith(("//", "*", "pragma ", "import ", "use ")):
            continue
        out.append((number, re.sub(r"\s+", " ", s)))
    return out


def _source_files(root: Path, lang: str) -> dict[str, str]:
    """The language's non-test source files under root: {relative path: text}."""
    test_dirs = _TEST_DIRS[lang]
    files = {}
    for f in sorted(root.rglob(LANG_GLOBS[lang])):
        parts = f.relative_to(root).parts
        if (
            test_dirs.intersection(parts[:-1])
            or "node_modules" in parts
            or f.name.endswith(".t.sol")
        ):
            continue
        files[f.relative_to(root).as_posix()] = f.read_text(
            encoding="utf-8", errors="replace"
        )
    return files


def _ratio(a: list[str], b: list[str]) -> float:
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def _best_match(
    code: list[str], name: str, upstream: dict[str, list[str]]
) -> tuple[str | None, float]:
    """The upstream file this target file is most likely a copy of."""
    same_name = [p for p in upstream if p.rsplit("/", 1)[-1] == name]
    if same_name:
        candidates = same_name
    else:
        # Possibly renamed: shortlist by the cheap upper bound, then compare.
        quick = sorted(
            upstream,
            key=lambda p: difflib.SequenceMatcher(
                None, upstream[p], code
            ).quick_ratio(),
            reverse=True,
        )
        candidates = quick[:5]
    scored = [(p, _ratio(upstream[p], code)) for p in candidates]
    return max(scored, key=lambda s: s[1], default=(None, 0.0))


def _changed_lines(up: list[str], tgt: list[tuple[int, str]]) -> set[int]:
    """Target line numbers whose code is changed or added relative to `up`."""
    matcher = difflib.SequenceMatcher(None, up, [c for _, c in tgt], autojunk=False)
    changed = set()
    for tag, _, _, j1, j2 in matcher.get_opcodes():
        if tag in ("replace", "insert"):
            changed.update(tgt[j][0] for j in range(j1, j2))
    return changed


# --- Building the lanes' codebase ---------------------------------------------


def _skeleton(lines: list[str]) -> list[str]:
    """A file block's lines with function bodies dropped: declarations stay
    (contracts, structs, state variables, events, signatures)."""
    out: list[str] = []
    depth, body_until, pending = 0, None, False
    for line in lines:
        m = _LINE.match(line)
        if not m:
            out.append(line)
            continue
        code = re.sub(r"//.*$", "", _STRING.sub('""', m.group(3)))
        opens, closes = code.count("{"), code.count("}")
        if body_until is not None:
            depth += opens - closes
            if depth < body_until:
                body_until = None
            continue
        before = depth
        depth += opens - closes
        item = _BODY_ITEM.search(code)
        brace = code.find("{")
        if item and opens and opens == closes and brace > item.start():
            # A one-line body (`function get() ... { return x; }`): keep the
            # signature only. A `{` before the keyword is not a body - e.g. a
            # one-line `interface I { function f() external; }` stays whole.
            out.append(
                f"{m.group(1)}:{m.group(2)} {m.group(3)[: m.group(3).find('{')]}{{ ... }}"
            )
            pending = False
            continue
        out.append(line)
        if item:
            pending = True
        if pending:
            if opens > closes:
                body_until = before + 1  # body opened here; skip until it closes
                pending = False
            elif opens or ";" in code:
                pending = False  # a declaration with no body
    return out


def _braces(code: str) -> int:
    """Net brace count of one line, ignoring strings and // comments."""
    code = re.sub(r"//.*$", "", _STRING.sub('""', code))
    return code.count("{") - code.count("}")


def _units(lines: list[str]) -> list[tuple[int, int, str, str]]:
    """Top-level Solidity units in numbered lines: (start, end, kind, name),
    end inclusive. A unit runs from its header to the brace that closes it."""
    found, i = [], 0
    while i < len(lines):
        m = _LINE.match(lines[i])
        u = _UNIT.match(m.group(3)) if m else None
        if not u:
            i += 1
            continue
        depth, opened, j = 0, False, i
        while j < len(lines):
            mj = _LINE.match(lines[j])
            if mj:
                delta = _braces(mj.group(3))
                opened = opened or "{" in mj.group(3)
                depth += delta
                if opened and depth <= 0:
                    break
            j += 1
        found.append((i, min(j, len(lines) - 1), u.group(1), u.group(2)))
        i = j + 1
    return found


def _unit_hash(lines: list[str]) -> str:
    """Hash of a unit's normalized code (comments and whitespace ignored)."""
    code = []
    for line in lines:
        m = _LINE.match(line)
        s = m.group(3).strip() if m else ""
        if s and not s.startswith(("//", "/*", "*")):
            code.append(re.sub(r"\s+", " ", s))
    return hashlib.sha1("\n".join(code).encode()).hexdigest()


def _numbered(source: str) -> list[str]:
    return [f"{i}: {line}" for i, line in enumerate(source.splitlines(), start=1)]


def _collapse_units(
    rel: str, lines: list[str], upstream: set[str], seen: dict[str, str], view: ForkView
) -> list[str]:
    """Collapse a file's Solidity units: a duplicate of an earlier unit becomes
    a one-line reference to it, a copy of an upstream unit keeps only its
    declarations, anything else stays as is (and is remembered in `seen`)."""
    out, last = [], 0
    for start, end, kind, name in _units(lines):
        out.extend(lines[last:start])
        unit = lines[start : end + 1]
        h = _unit_hash(unit)
        number = _LINE.match(unit[0]).group(1)
        if h in seen:
            out.append(
                f"{number}: {kind} {name} {{ ... }} // identical to {seen[h]} above"
            )
            view.duplicate_units += 1
        else:
            seen[h] = f"{rel}:{name}"
            if h in upstream:
                out.extend(_skeleton(unit))
                view.upstream_units += 1
            else:
                out.extend(unit)
        last = end + 1
    out.extend(lines[last:])
    return out


def focus(blob: str, target: Path, lang: str, upstream_spec: str) -> ForkView:
    """Compare `target` with its upstream and build the lanes' codebase.

    Args:
        blob: the full codebase (codebase.load_codebase) the rest of the run
            uses; its file list and line numbers are kept.
        target: the audited directory, read for the comparison.
        lang: "solidity" or "rust".
        upstream_spec: the --upstream value (URL[@ref] or a local directory).

    Raises:
        ForkError: if the upstream can't be fetched, or has no source files
            of this language.
    """
    root, label = fetch_upstream(upstream_spec)
    upstream_src = _source_files(root, lang)
    if not upstream_src:
        raise ForkError(f"Upstream {label} has no {lang} source files.")
    upstream_code = {p: [c for _, c in _code_lines(s)] for p, s in upstream_src.items()}
    by_hash = {
        hashlib.sha1("\n".join(c).encode()).hexdigest(): p
        for p, c in upstream_code.items()
    }

    # Solidity is compared unit by unit too: forks often flatten files, so the
    # same library (SafeMath, SafeERC20, ...) appears in many of them.
    solidity = lang == "solidity"
    upstream_units = (
        {
            _unit_hash(_numbered(s)[a : b + 1])
            for s in upstream_src.values()
            for a, b, _, _ in _units(_numbered(s))
        }
        if solidity
        else set()
    )
    seen: dict[str, str] = {}

    view = ForkView(blob="", upstream=label)
    parts = [_HEADER.format(upstream=label)]
    for rel, block in split_files(blob).items():
        lines = block.rstrip("\n").split("\n")
        source = (target / rel).read_text(encoding="utf-8", errors="replace")
        tgt = _code_lines(source)
        code = [c for _, c in tgt]
        same = by_hash.get(hashlib.sha1("\n".join(code).encode()).hexdigest())
        if same:
            view.identical[rel] = same
            note = f"// FORK: identical to upstream {same} - declarations only"
            if solidity:
                # Remember its units so later copies can point back here.
                for a, b, _, name in _units(lines):
                    seen.setdefault(_unit_hash(lines[a : b + 1]), f"{rel}:{name}")
            lines = _skeleton(lines)
        else:
            match, ratio = _best_match(code, rel.rsplit("/", 1)[-1], upstream_code)
            if match and ratio >= _MIN_SIMILARITY:
                changed = _changed_lines(upstream_code[match], tgt)
                view.modified[rel] = (match, len(changed))
                note = (
                    f"// FORK: modified from upstream {match} "
                    f"({len(changed)} changed line(s), marked N:+)"
                )
                lines = [
                    f"{m.group(1)}:+ {m.group(3)}"
                    if (m := _LINE.match(ln)) and int(m.group(1)) in changed
                    else ln
                    for ln in lines
                ]
            else:
                view.new.append(rel)
                note = "// FORK: new - no upstream counterpart, shown in full"
            if solidity:
                lines = _collapse_units(rel, lines, upstream_units, seen, view)
        parts.append("\n".join([lines[0], note, *lines[1:]]) + "\n")
    view.blob = "\n".join(parts)
    return view
