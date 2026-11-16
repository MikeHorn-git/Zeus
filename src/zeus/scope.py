"""Bug bounty program scopes, found automatically for the audited target.

Triage (triage.py) decides REPORT / DOWNGRADE / DROP against a program's scope:
which assets are covered, which impacts pay at which severity, and what is
excluded. Instead of copying that by hand, `--scope immunefi` makes zeus look
the program up itself:

    python -m zeus.run --triage target/runs/run-X.json --scope immunefi
    python -m zeus.run --triage target/runs/run-X.json --scope immunefi:raydium

The program is matched from the target's own identifiers, against the assets
each program lists:
- the git remote (github.com/owner/repo): Immunefi lists assets as GitHub
  URLs, often file by file, so this also tells which target files are in scope;
- Solana program ids from `declare_id!(...)`, against explorer-link assets.
If nothing matches (or several programs tie), pass the slug after a colon.

Only Immunefi is supported for now (PLATFORMS). Its public program list,
https://immunefi.com/public-api/bounties.json, is cached for _CACHE_TTL_SECONDS
under <repo>/target/cache/ (gitignored); if a refresh fails, the cache is used.
"""

import difflib
import json
import re
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

# Where zeus can look a program up. The value after --scope's colon (if any)
# is that platform's program slug.
PLATFORMS = ("immunefi",)

IMMUNEFI_API = "https://immunefi.com/public-api/bounties.json"
IMMUNEFI_SCOPE_URL = "https://immunefi.com/bug-bounty/{slug}/scope/"

# <repo>/target/cache - this file is <repo>/src/zeus/scope.py. target/ is
# gitignored, so the cached program list never ends up in a commit.
_CACHE_DIR = Path(__file__).resolve().parents[2] / "target" / "cache"
_CACHE_TTL_SECONDS = 6 * 3600

# The severities programs list impacts under, worst first.
SCOPE_SEVERITIES = ("critical", "high", "medium", "low")

# Asset and impact types zeus audits: smart contracts / on-chain programs. The
# others (websites_and_applications, blockchain_dlt) are left out of the rules.
_ASSET_TYPE = "smart_contract"

# More in-scope assets than this (when none map onto the target) are summed up
# as a count rather than listed, to keep the prompt small.
_MAX_LISTED_ASSETS = 40

_REMOTE_REPO = re.compile(
    r"github\.com[:/]([\w.-]+)/([\w.-]+?)(?:\.git)?/?$", re.IGNORECASE
)
_ASSET_REPO = re.compile(
    r"github\.com/([\w.-]+)/([\w.-]+)(?:/(?:blob|tree)/[^/]+/?(.*))?", re.IGNORECASE
)
_DECLARE_ID = re.compile(r'declare_id!\s*\(\s*"([1-9A-HJ-NP-Za-km-z]{32,44})"\s*\)')


class ScopeError(ValueError):
    """A scope that can't be looked up: unknown platform, no network and no
    cache, or no program matching the target."""


@dataclass(frozen=True)
class Scope:
    """One bounty program's scope, as found for one target.

    Attributes:
        name: the program's name, e.g. "Raydium".
        platform: where it is listed, e.g. "immunefi".
        slug: the program's id on that platform.
        url: the scope page, so a reader can check the source.
        match: how the program was found, e.g. "repository raydium-io/raydium-cp-swap".
        assets: in-scope assets that concern the target, as display lines -
            paths relative to the target root where they map onto it.
        other_assets: how many more in-scope smart-contract assets the program
            lists elsewhere (other repositories, deployed addresses).
        impacts: severity -> the impacts listed under it, word for word.
        out_of_scope: the program's exclusions, word for word (program-specific
            first, then the platform defaults).
        known_issues: issues the program already knows about.
        notes: anything else that affects payment (paused, PoC requirements).
        repo_asset_paths: in-scope asset paths in the target's own repository
            (repo-relative; "" = the whole repository).
        target_prefix: the target directory relative to its repository root,
            or None if the target is not in a matched repository.
    """

    name: str
    platform: str
    slug: str
    url: str
    match: str
    assets: tuple[str, ...] = ()
    other_assets: int = 0
    impacts: dict[str, tuple[str, ...]] = field(default_factory=dict)
    out_of_scope: tuple[str, ...] = ()
    known_issues: tuple[str, ...] = ()
    notes: tuple[str, ...] = ()
    repo_asset_paths: tuple[str, ...] = ()
    target_prefix: str | None = None

    def covers(self, rel_file: str) -> bool | None:
        """Whether a file (relative to the target root) is a listed asset.

        None when the program's assets couldn't be mapped onto the target's
        files (no repository match), so the answer is unknown.
        """
        if self.target_prefix is None or not self.repo_asset_paths:
            return None
        repo_file = (
            f"{self.target_prefix}/{rel_file}" if self.target_prefix else rel_file
        )
        return any(
            p == "" or repo_file == p or repo_file.startswith(p.rstrip("/") + "/")
            for p in self.repo_asset_paths
        )


def _bullets(items: tuple[str, ...]) -> str:
    return "\n".join(f"- {item}" for item in items)


def build_rules(scope: Scope) -> str:
    """Render a Scope into the program-rules text triage receives.

    The headings match what triage.py's program-rules block tells the model to
    look for (assets in scope, impacts in scope per severity, out of scope).
    Empty sections are left out, so "no assets listed" reads as "not
    restricted" rather than "nothing is in scope".
    """
    parts = [f"## Program: {scope.name} ({scope.platform})\nSource: {scope.url}"]
    if scope.assets:
        lines = [
            "## Assets in scope",
            (
                "Paths are relative to the audited codebase (its `// FILE:` "
                "markers); a file not listed here is not an in-scope asset."
            ),
            _bullets(scope.assets),
        ]
        if scope.other_assets:
            lines.append(
                f"(The program lists {scope.other_assets} more in-scope assets "
                "outside this codebase.)"
            )
        parts.append("\n".join(lines))
    if scope.impacts:
        lines = ["## Impacts in scope"]
        for severity in SCOPE_SEVERITIES:
            if scope.impacts.get(severity):
                lines.append(
                    f"### {severity.capitalize()}\n" + _bullets(scope.impacts[severity])
                )
        parts.append("\n".join(lines))
    if scope.out_of_scope:
        parts.append("## Out of scope\n" + "\n\n".join(scope.out_of_scope))
    if scope.known_issues:
        parts.append("## Known issues (not eligible)\n" + _bullets(scope.known_issues))
    if scope.notes:
        parts.append("## Notes\n" + "\n\n".join(scope.notes))
    return "\n\n".join(parts)


def parse_scope_ref(ref: str) -> tuple[str, str | None]:
    """Split a --scope value into (platform, slug or None)."""
    platform, _, slug = ref.partition(":")
    platform = platform.strip().lower()
    if platform not in PLATFORMS:
        raise ScopeError(
            f"Unknown scope platform {platform!r}. Supported: {', '.join(PLATFORMS)} "
            "(e.g. --scope immunefi, or --scope immunefi:<program-slug>)."
        )
    return platform, slug.strip() or None


# --- Target identifiers -----------------------------------------------------


def _git(target: Path, *args: str) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "-C", str(target), *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    return proc.stdout.strip() if proc.returncode == 0 else None


def _target_repo(target: Path) -> tuple[tuple[str, str] | None, str | None]:
    """The target's GitHub (owner, repo) from its git remote, lowercased, and
    the target's path relative to the repository root ("" = the root)."""
    remote = _git(target, "remote", "get-url", "origin")
    m = _REMOTE_REPO.search(remote or "")
    if not m:
        return None, None
    top = _git(target, "rev-parse", "--show-toplevel")
    prefix = None
    if top:
        try:
            prefix = target.resolve().relative_to(Path(top).resolve()).as_posix()
            prefix = "" if prefix == "." else prefix
        except ValueError:
            prefix = None
    return (m.group(1).lower(), m.group(2).lower()), prefix


def _program_ids(target: Path) -> set[str]:
    """Solana program ids declared in the target's Rust sources."""
    ids: set[str] = set()
    for f in target.rglob("*.rs"):
        try:
            ids.update(
                _DECLARE_ID.findall(f.read_text(encoding="utf-8", errors="replace"))
            )
        except OSError:
            continue
    return ids


# --- Immunefi ---------------------------------------------------------------


def _immunefi_programs() -> list[dict]:
    """Immunefi's public program list, from the cache when it is fresh."""
    cache = _CACHE_DIR / "immunefi-bounties.json"
    if cache.is_file() and time.time() - cache.stat().st_mtime < _CACHE_TTL_SECONDS:
        return json.loads(cache.read_text(encoding="utf-8"))
    try:
        request = urllib.request.Request(
            IMMUNEFI_API, headers={"User-Agent": "zeus (bug bounty scope lookup)"}
        )
        with urllib.request.urlopen(request, timeout=60) as response:
            body = response.read()
        programs = json.loads(body)
        if not isinstance(programs, list):
            raise TypeError("expected a JSON list of programs")
    except (urllib.error.URLError, TimeoutError, ValueError, TypeError) as err:
        if cache.is_file():
            age_h = (time.time() - cache.stat().st_mtime) / 3600
            print(
                f"[scope] could not refresh Immunefi's program list ({err}); "
                f"using the cached copy from {age_h:.0f}h ago"
            )
            return json.loads(cache.read_text(encoding="utf-8"))
        raise ScopeError(f"Could not fetch Immunefi's program list: {err}") from err
    cache.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache.with_suffix(".tmp")
    tmp.write_bytes(body)
    tmp.replace(cache)
    return programs


def _asset_repo_path(url: str) -> tuple[tuple[str, str], str] | None:
    """((owner, repo), repo-relative path) for a GitHub asset URL, else None."""
    m = _ASSET_REPO.search(url or "")
    if not m:
        return None
    return (m.group(1).lower(), m.group(2).lower()), (m.group(3) or "").strip("/")


def _relative_to_target(path: str, prefix: str | None) -> str:
    """Display a repo-relative asset path relative to the audited codebase."""
    if prefix is None:
        return path or "(the whole repository)"
    if prefix == "":
        return path or "(the whole audited codebase)"
    if path.startswith(prefix + "/"):
        return path[len(prefix) + 1 :]
    if path in ("", prefix) or prefix.startswith(path + "/"):
        return "(the whole audited codebase)"
    return f"{path} (in the same repository, outside the audited codebase)"


def _immunefi_scope(
    program: dict,
    repo: tuple[str, str] | None,
    prefix: str | None,
    ids: set[str],
    match: str,
) -> Scope:
    """Build a Scope from one program entry of Immunefi's list."""
    assets = [a for a in program.get("assets") or [] if a.get("type") == _ASSET_TYPE]
    repo_paths: list[str] = []
    shown: list[str] = []
    other = 0
    for a in assets:
        url = a.get("url") or ""
        parsed = _asset_repo_path(url)
        if repo and parsed and parsed[0] == repo:
            repo_paths.append(parsed[1])
            shown.append(_relative_to_target(parsed[1], prefix))
        elif any(i in url for i in ids):
            shown.append(url)
        else:
            other += 1
    if not shown:
        # Nothing maps onto the target: list the program's own assets instead,
        # so triage can still see that the target's code isn't among them.
        listed = [a.get("url") or "" for a in assets]
        shown = listed[:_MAX_LISTED_ASSETS]
        other = len(listed) - len(shown)

    impacts: dict[str, list[str]] = {}
    for i in program.get("impacts") or []:
        severity, title = i.get("severity"), (i.get("title") or "").strip()
        listed = (
            impacts.setdefault(severity, []) if severity in SCOPE_SEVERITIES else []
        )
        if i.get("type") == _ASSET_TYPE and title and title not in listed:
            listed.append(title)

    out_of_scope = tuple(
        text.strip()
        for text in (
            program.get("customOutOfScopeInformation"),
            program.get("outOfScopeAndRules"),
            program.get("defaultOutOfScopeSmartContract"),
            program.get("defaultOutOfScopeGeneral"),
        )
        if text and len(text.strip()) > 2
    )
    known = tuple(
        f"{k.get('description', '').strip()}"
        + (f" ({k['link']})" if k.get("link") else "")
        for k in program.get("knownIssues") or []
        if (k.get("description") or "").strip()
    )
    notes: list[str] = []
    if program.get("isPaused"):
        notes.append(
            f"The program is PAUSED: {program.get('pausedMessage') or 'no reason given'}"
        )
    poc = [
        p
        for p in program.get("pocPerTypeAndSeverity") or []
        if p.startswith(_ASSET_TYPE)
    ]
    if poc:
        severities = ", ".join(p.split(" - ", 1)[-1] for p in poc)
        notes.append(
            f"A proof of concept is required for smart-contract reports of: {severities}."
        )
    if (program.get("defaultFeasibilityLimitations") or "").strip():
        notes.append(
            "Feasibility limitations:\n"
            + program["defaultFeasibilityLimitations"].strip()
        )

    slug = program.get("slug") or ""
    return Scope(
        name=program.get("project") or slug,
        platform="immunefi",
        slug=slug,
        url=IMMUNEFI_SCOPE_URL.format(slug=slug),
        match=match,
        assets=tuple(shown),
        other_assets=other,
        impacts={s: tuple(t) for s, t in impacts.items() if t},
        out_of_scope=out_of_scope,
        known_issues=known,
        notes=tuple(notes),
        repo_asset_paths=tuple(repo_paths),
        target_prefix=prefix if repo_paths else None,
    )


def find_scope(ref: str, target: Path) -> Scope:
    """Look up the bounty program for `target` on the platform `ref` names.

    Args:
        ref: the --scope value: "immunefi" to match automatically, or
            "immunefi:<slug>" to pick a program.
        target: the audited codebase directory.

    Raises:
        ScopeError: unknown platform, program list unavailable, no program
            matching the target, or a tie between several.
    """
    _, slug = parse_scope_ref(ref)  # validates the platform; immunefi is the only one
    programs = _immunefi_programs()
    repo, prefix = _target_repo(target)
    ids = _program_ids(target)

    def hits(program: dict) -> tuple[int, int]:
        """(assets in the target's repository, assets naming a program id)."""
        by_repo = by_id = 0
        for a in program.get("assets") or []:
            if a.get("type") != _ASSET_TYPE:
                continue
            url = a.get("url") or ""
            parsed = _asset_repo_path(url)
            by_repo += bool(repo and parsed and parsed[0] == repo)
            by_id += any(i in url for i in ids)
        return by_repo, by_id

    if slug:
        program = next((p for p in programs if p.get("slug") == slug), None)
        if program is None:
            close = difflib.get_close_matches(
                slug, [p.get("slug") or "" for p in programs], n=5
            )
            hint = f" Close matches: {', '.join(close)}." if close else ""
            raise ScopeError(f"No Immunefi program with slug {slug!r}.{hint}")
        by_repo, by_id = hits(program)
        if not (by_repo or by_id):
            print(
                f"[scope] warning: {slug} lists none of the target's repository or "
                "program ids as assets - triage will see its code as outside the scope"
            )
        return _immunefi_scope(program, repo, prefix, ids, f"chosen by slug {slug}")

    if repo is None and not ids:
        raise ScopeError(
            "Can't identify the target: it has no GitHub git remote and no Solana "
            "declare_id!. Pass the program yourself: --scope immunefi:<slug>."
        )
    scored: list[tuple[int, tuple[int, int], dict]] = []
    for program in programs:
        h = hits(program)
        if sum(h):
            scored.append((sum(h), h, program))
    scored.sort(key=lambda c: c[0], reverse=True)

    identifiers = [f"repository {'/'.join(repo)}"] if repo else []
    identifiers += [f"program id {i}" for i in sorted(ids)]
    looked_for = ", ".join(identifiers)
    if not scored:
        raise ScopeError(
            f"No Immunefi program lists this target ({looked_for}). It may not have a "
            "bounty there - or pass the program yourself: --scope immunefi:<slug>."
        )
    if len(scored) > 1 and scored[0][0] == scored[1][0]:
        tied = ", ".join(
            p.get("slug") or "?" for n, _, p in scored if n == scored[0][0]
        )
        raise ScopeError(
            f"Several Immunefi programs list this target equally: {tied}. "
            "Pick one: --scope immunefi:<slug>."
        )
    _, (by_repo, by_id), program = scored[0]
    how = []
    if by_repo:
        how.append(f"repository {'/'.join(repo)} ({by_repo} assets)")
    if by_id:
        how.append(f"program id ({by_id} assets)")
    return _immunefi_scope(
        program, repo, prefix, ids, "matched by " + " and ".join(how)
    )
