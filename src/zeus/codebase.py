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
"""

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


def load_codebase(path: str, lang: str) -> str:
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
    if not src_files:
        raise ValueError(
            f"No {lang} source files ({glob}) found under {path}. "
            "Check the path, or pick the other language flag."
        )

    parts: list[str] = []
    total = 0
    for file in src_files:
        rel = file.relative_to(root)
        source = file.read_text(encoding="utf-8", errors="replace")

        # Prefix each line with its 1-based line number so the model can cite
        # real `file:line` locations. A raw concatenation carries no line data,
        # so any line the model returned would otherwise be fabricated.
        numbered = "\n".join(
            f"{i}: {line}" for i, line in enumerate(source.splitlines(), start=1)
        )
        block = f"// FILE: {rel}\n{numbered}\n"

        total += len(block)
        if total > MAX_CHARS:
            raise ValueError(
                f"Codebase exceeds {MAX_CHARS:,} chars after adding {rel}. "
                "Raise MAX_CHARS or scan fewer files. (Later modules split big "
                "codebases up instead of sending them whole.)"
            )
        parts.append(block)

    return "\n".join(parts)
