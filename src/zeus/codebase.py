"""Load a smart-contract codebase into a single text blob.

The naive move most people skip: just give the model everything at once. A
frontier model has a big context window, so for a small protocol we can drop the
whole thing into one prompt and let the model reason across files.

`load_codebase` walks a directory, reads every source file for ONE language —
Solidity (.sol) or Solana/Rust (.rs) — and concatenates them with a `// FILE:`
marker before each one so the model (and you) can tell where each file starts.
(`//` is a comment in both languages, so the same marker reads cleanly whichever
one the protocol is written in.) A run targets a single language on purpose: it
loads only that language's files and runs only that language's specialists, so
you never pay tokens to send Rust to a Solidity lens or vice versa. Within each
file we also prefix every source line with its line number, so when the model
cites `file:line` that number is real and a reader can verify it — evidence
discipline starts at the input.

By default the blob is also trimmed of what isn't deployed code: test code
(Rust `#[cfg(test)]` items and test directories, Solidity `*.t.sol` and test
directories), plain `//` comments, and blank lines. Every call sends the whole
blob, so this cuts input tokens on every call - 14.5% on raydium cp-swap. Doc
comments (`///`, `//!`) stay because they state intended behavior, plain
comments carrying a marker like TODO or SAFETY stay because they point at weak
spots, and the kept lines keep their ORIGINAL line numbers, so `file:line`
citations still match the file on disk.
"""

import re
from pathlib import Path

# The glob per supported language. A run picks exactly one (see the --solidity /
# --rust flags in run.py); the key is the canonical language name threaded
# through load_codebase and the specialist fan-out.
LANG_GLOBS = {
    "solidity": "*.sol",
    "rust": "*.rs",
}

# A safety rail. If the concatenated code is bigger than this, we stop instead
# of silently sending a giant (and expensive, maybe over-limit) prompt. For a
# small protocol like our target this is comfortably enough; raise it when you
# point zeus at something larger.
MAX_CHARS = 400_000

# Directories whose files are test code, skipped when trimming.
_TEST_DIRS = {
    "solidity": {"test", "tests"},
    "rust": {"tests", "benches"},
}

# Plain comments with one of these markers are kept when trimming: a TODO or a
# SAFETY note is often exactly where an auditor should look.
_KEEP_MARKERS = re.compile(r"\b(TODO|FIXME|XXX|HACK|BUG|SAFETY|AUDIT)\b")

_CFG_TEST = re.compile(r"#\[cfg\(test\)\]")
# A raw string opener (r"..., r#"..., br"...), so braces inside it are skipped.
_RAW_STRING = re.compile(r'b?r(#*)"')
# A char literal ('x', '\n', '\u{1F600}') as opposed to a lifetime ('a).
_CHAR_LITERAL = re.compile(r"'(?:\\(?:u\{[0-9a-fA-F]+\}|x[0-9a-fA-F]{2}|.)|[^\\'\n])'")
_EXTERNAL_MOD = re.compile(r"\bmod\s+(\w+)\s*;$")


def _rust_item_end(source: str, i: int) -> int | None:
    """Index just past the Rust item starting at `i`: its first top-level `;`,
    or the `}` that closes its first `{`.

    Strings, raw strings, char literals and comments are skipped so braces
    inside them don't count. Returns None if the file ends first (or the
    braces don't balance) - the caller then leaves the item in place rather
    than risk dropping the rest of the file.
    """
    depth = 0
    n = len(source)
    while i < n:
        if source.startswith("//", i):
            j = source.find("\n", i)
            i = n if j < 0 else j
            continue
        if source.startswith("/*", i):
            j = source.find("*/", i + 2)
            if j < 0:
                return None
            i = j + 2
            continue
        raw = _RAW_STRING.match(source, i)
        if raw and (i == 0 or not (source[i - 1].isalnum() or source[i - 1] == "_")):
            j = source.find('"' + raw.group(1), raw.end())
            if j < 0:
                return None
            i = j + 1 + len(raw.group(1))
            continue
        c = source[i]
        if c == '"':
            i += 1
            while i < n and source[i] != '"':
                i += 2 if source[i] == "\\" else 1
            i += 1
            continue
        if c == "'":
            char = _CHAR_LITERAL.match(source, i)
            if char:
                i = char.end()
                continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
            if depth < 0:
                return None
        elif c == ";" and depth == 0:
            return i + 1
        i += 1
    return None


def _rust_test_items(source: str) -> tuple[set[int], list[str]]:
    """Lines belonging to `#[cfg(test)]` items, and external test module names.

    Covers inline modules (`mod tests { ... }`), test-only functions and
    `use` lines, and out-of-line modules (`mod tests;`), whose names are
    returned so the caller can skip their files too.

    Returns:
        (line numbers to drop, 1-based; names of `#[cfg(test)] mod name;`).
    """
    drop: set[int] = set()
    external: list[str] = []
    for m in _CFG_TEST.finditer(source):
        end = _rust_item_end(source, m.end())
        if end is None:
            continue
        first = source.count("\n", 0, m.start()) + 1
        last = source.count("\n", 0, end - 1) + 1
        drop.update(range(first, last + 1))
        ext = _EXTERNAL_MOD.search(source[m.end() : end].strip())
        if ext:
            external.append(ext.group(1))
    return drop, external


def _external_mod_files(file: Path, names: list[str]) -> set[Path]:
    """Where Rust looks for out-of-line modules `names` declared in `file`."""
    # lib.rs / main.rs / mod.rs own their directory; foo.rs owns foo/.
    owner = (
        file.parent
        if file.name in ("lib.rs", "main.rs", "mod.rs")
        else file.with_suffix("")
    )
    paths: set[Path] = set()
    for name in names:
        paths.update({owner / f"{name}.rs", owner / name / "mod.rs"})
    return paths


def _keep_line(line: str) -> bool:
    """Whether a source line survives trimming (test items are handled apart)."""
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("//") and not stripped.startswith(("///", "//!")):
        return bool(_KEEP_MARKERS.search(stripped))
    return True


def load_codebase(path: str, lang: str, trim: bool = True) -> str:
    """Concatenate every source file for `lang` under `path` into one blob.

    Each file is preceded by a `// FILE: <relative/path>` marker so the model
    knows which file it is reading, and every source line is prefixed with its
    original line number so the model can cite `file:line` locations that are
    real and verifiable rather than guessed.

    Args:
        path: directory to scan (recursively). Everything under it is included —
              contracts, interfaces, and Rust/Anchor programs alike — because
              the model needs the interfaces to understand the contracts.
        lang: which language to load, a key of LANG_GLOBS ("solidity" or
              "rust"). Only that language's files are read; the other is
              ignored, so a mixed or mislabeled directory never leaks the wrong
              language into the prompt.
        trim: drop test code, plain comments and blank lines (see the module
              docstring). Kept lines keep their original line numbers.

    Returns:
        One big string: every matching source file, in sorted path order, each
        with a header marker.

    Raises:
        ValueError:        if `lang` is unknown, no matching files are found, or
                           the combined size exceeds MAX_CHARS.
        FileNotFoundError: if `path` is not a directory.
    """
    if lang not in LANG_GLOBS:
        known = ", ".join(sorted(LANG_GLOBS))
        raise ValueError(f"Unknown lang {lang!r}. Known languages: {known}")

    root = Path(path)
    if not root.is_dir():
        raise FileNotFoundError(f"Not a directory: {path}")

    glob = LANG_GLOBS[lang]
    # Sort so the output is stable run-to-run — a deterministic harness starts
    # with deterministic inputs.
    src_files = sorted(root.rglob(glob))
    if trim:
        test_dirs = _TEST_DIRS[lang]
        src_files = [
            f
            for f in src_files
            if not test_dirs.intersection(f.relative_to(root).parts[:-1])
            and not f.name.endswith(".t.sol")
        ]
    if not src_files:
        raise ValueError(
            f"No {lang} source files ({glob}) found under {path}. "
            "Check the path, or pick the other language flag."
        )

    sources = {f: f.read_text(encoding="utf-8", errors="replace") for f in src_files}

    # Rust test items first, across all files: an out-of-line `mod tests;` in
    # one file means another file is test code too.
    test_lines: dict[Path, set[int]] = {}
    skip_files: set[Path] = set()
    if trim and lang == "rust":
        for file, source in sources.items():
            drop, external = _rust_test_items(source)
            test_lines[file] = drop
            skip_files |= _external_mod_files(file, external)

    parts: list[str] = []
    total = 0
    for file, source in sources.items():
        if file in skip_files:
            continue
        rel = file.relative_to(root)
        drop = test_lines.get(file, set())

        # Prefix each line with its 1-based line number so the model can cite
        # real `file:line` locations. A raw concatenation carries no line data,
        # so any line the model returned would otherwise be fabricated. When
        # trimming, dropped lines leave gaps but never renumber what's kept.
        numbered = [
            f"{i}: {line}"
            for i, line in enumerate(source.splitlines(), start=1)
            if not trim or (i not in drop and _keep_line(line))
        ]
        if not numbered:
            continue
        block = f"// FILE: {rel}\n" + "\n".join(numbered) + "\n"

        total += len(block)
        if total > MAX_CHARS:
            raise ValueError(
                f"Codebase exceeds {MAX_CHARS:,} chars after adding {rel}. "
                "Raise MAX_CHARS or scan fewer files. (Later modules split big "
                "codebases up instead of sending them whole.)"
            )
        parts.append(block)

    if not parts:
        raise ValueError(f"Nothing left to audit under {path} after trimming.")
    return "\n".join(parts)


# --- Picking the files a set of findings is about ---------------------------
# The judge only needs the code the findings are about, not the whole blob.
# "About" = files the findings mention by path, plus files that define the
# functions and types they name (a finding citing `adjust_creator_fee_rate` is
# verified in the file that defines it, even if it never names that file).

_FILE_MARKER = re.compile(r"^// FILE: (.+)$", re.MULTILINE)

# Rust and Solidity definitions. `mod` is left out on purpose: `mod foo;` in a
# mod.rs only re-exports, it isn't where foo's code lives.
_DEFINITION = re.compile(
    r"\b(?:fn|struct|enum|trait|const|static|type|impl|function|contract|"
    r"interface|library|modifier|event)\s+([A-Za-z_]\w*)"
)

# A name defined in more files than this (e.g. `new`, `update`) says too
# little about where to look, so it doesn't pull files in.
_MAX_DEFINING_FILES = 3


def split_files(blob: str) -> dict[str, str]:
    """Split a load_codebase blob back into per-file blocks, keyed by path.

    Each block keeps its `// FILE:` marker and numbered lines, so blocks can
    be re-joined into a smaller blob of the same format.
    """
    marks = list(_FILE_MARKER.finditer(blob))
    return {
        m.group(1): blob[m.start() : nxt.start() if nxt else len(blob)].rstrip("\n")
        + "\n"
        for m, nxt in zip(marks, [*marks[1:], None], strict=True)
    }


def _code_names(text: str) -> set[str]:
    """Identifiers a finding's text names: anything in `backticks`, plus bare
    words that look like code (snake_case or camelCase), not plain English."""
    names: set[str] = set()
    for code in re.findall(r"`([^`]+)`", text):
        names.update(re.findall(r"[A-Za-z_]\w*", code))
    names.update(
        w
        for w in re.findall(r"\b[A-Za-z_]\w{3,}\b", text)
        if "_" in w or re.search(r"[a-z][A-Z]", w)
    )
    return names


def files_for_findings(blob: str, texts: list[str]) -> list[str]:
    """The files of `blob` that a set of findings is about, in blob order.

    A file counts if a finding's text mentions it by path - its full path or
    any trailing part of it that identifies one file only (`admin/foo.rs`,
    or `foo.rs` when no other foo.rs exists) - or if it defines a function or
    type a finding names, and at most _MAX_DEFINING_FILES files define it.

    Args:
        blob: a load_codebase blob.
        texts: the findings' text (location, description, impact, steps).

    Returns:
        Matching paths, or [] if the findings mention nothing in the blob.
    """
    blocks = split_files(blob)

    owners_of_suffix: dict[str, set[str]] = {}
    for path in blocks:
        parts = path.split("/")
        for k in range(len(parts)):
            owners_of_suffix.setdefault("/".join(parts[k:]), set()).add(path)

    defined_in: dict[str, set[str]] = {}
    for path, block in blocks.items():
        for name in _DEFINITION.findall(block):
            defined_in.setdefault(name, set()).add(path)

    picked: set[str] = set()
    for text in texts:
        for suffix, owners in owners_of_suffix.items():
            if len(owners) == 1 and re.search(
                rf"(?<![\w.-]){re.escape(suffix)}(?![\w-])", text
            ):
                picked |= owners
        for name in _code_names(text):
            owners = defined_in.get(name, set())
            if 1 <= len(owners) <= _MAX_DEFINING_FILES:
                picked |= owners
    return [path for path in blocks if path in picked]


def select_files(blob: str, paths: list[str]) -> str:
    """A smaller blob with only `paths`, same format and order as `blob`."""
    blocks = split_files(blob)
    return "\n".join(blocks[p] for p in blocks if p in set(paths))
