"""PoC: prove judged findings by writing and running a test for each one.

The judge says a finding is real and triage says it would pay; neither ran
anything. This step asks the model for one test file per finding, written in
the project's own test framework against its own fixtures, that asserts the
impact the finding claims - then runs it. A finding whose test passes is
PROVEN; anything else (fails, doesn't compile, no assertion) is UNPROVEN,
after up to _REPAIRS repair attempts fed the error output.

Everything runs locally: the test executes in a throwaway copy of the
project (dependency folders are symlinked and only read; build outputs are
rebuilt in the copy), with RPC
and private-key variables removed from its environment, so it cannot reach a
live network. The audited directory is never modified.

Supported frameworks: Foundry (`forge test`), Hardhat (`npx hardhat test`)
and Anchor. Anchor PoCs run natively in solana-program-test - in-process, no
validator and no compiled .so - through a small `zeus-poc` crate Zeus adds to
the copy's workspace, with one entry wrapper per program. That is less
faithful than the on-chain VM (no compute budget, no BPF-specific behavior)
but needs no Solana toolchain.

ZEUS_POC_RUNNER prefixes the command, for toolchains that are not installed,
e.g. "nix shell nixpkgs#nodejs -c" or "nix shell nixpkgs#rustup -c" (rustup
honors the project's rust-toolchain.toml).

The PoC folder (`--poc-dir`, default target/poc-cache) holds the throwaway
copies, a shared Cargo build directory - a Solana dependency tree compiles
once, not once per finding - and, unless already set, RUSTUP_HOME and
CARGO_HOME. Builds are large (several GB), so it should not live under /tmp.

Runs on a saved run: `zeus --poc RUN.json [--save] [--poc-dir DIR]`.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from . import llm
from .codebase import files_for_findings, load_codebase, select_files
from .schema import Finding

# Findings worth proving: what triage would report, at medium or above.
_MIN_SEVERITY = {"medium", "high", "critical"}

# Repair attempts after the first try, each fed the failing output.
_REPAIRS = 2

# Seconds one test command may run (a first Rust build is long).
_TIMEOUTS = {"foundry": 600, "hardhat": 600, "anchor": 2400}

# Dependency folders symlinked into the throwaway copy: only ever read.
_LINKED = {"node_modules", "lib", ".git"}
# Build outputs left out of the copy: the test run rebuilds them there, so it
# never writes into the audited project.
_SKIPPED = {"target", "out", "cache", "artifacts", "coverage", "typechain-types"}

# Environment variables that could point a test at a live network or key.
_SECRET_ENV = re.compile(
    r"RPC|PRIVATE_KEY|MNEMONIC|ETHERSCAN|ALCHEMY|INFURA", re.IGNORECASE
)

_ASSERTION = re.compile(r"\b(assert\w*|expect|require|vm\.expectRevert|should)\b")


def _runs_project_code(fw: Framework, code: str) -> bool:
    """Does the test exercise the project's code rather than a copy of it?

    Anchor: it processes a transaction, or calls a function of a program
    crate (`liquidity::state::x(...)`, `vaults::utils::y(...)`). Foundry and
    Hardhat: it imports or deploys something from the project.
    """
    if fw.name == "anchor":
        if re.search(r"\bprocess_transaction\w*\s*\(", code):
            return True
        libs = "|".join(re.escape(lib) for _p, lib, _r in fw.programs or [])
        return bool(libs) and bool(
            re.search(rf"\b(?:{libs})::(?:\w+::)*[a-z_]\w*\s*[(<]", code)
        )
    if fw.name == "foundry":
        return bool(
            re.search(
                r'import\s+[^;]*"(?:\.\./)+(?!lib/)[^"]*\.sol"|new\s+[A-Z]\w*\s*\(',
                code,
            )
        )
    return bool(
        re.search(
            r"deployContract|getContractAt|getContractFactory|\.deploy\(|artifacts|\.\./",
            code,
        )
    )


@dataclass
class Framework:
    name: str  # "foundry" | "hardhat" | "anchor"
    root: Path  # the project root (holds the config file)
    test_dir: str  # where tests live, relative to root
    suffix: str  # test file suffix
    # Anchor only: (package name, library name, dir relative to root) per program.
    programs: list[tuple[str, str, str]] | None = None


_HARNESS = "zeus-poc"  # the crate Zeus adds to an Anchor workspace copy


def _anchor_programs(root: Path) -> list[tuple[str, str, str]]:
    """(package, lib name, dir) for each program crate under programs/."""
    found = []
    for manifest in sorted((root / "programs").glob("*/Cargo.toml")):
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
        package = data.get("package", {}).get("name")
        if not package:
            continue
        lib = data.get("lib", {}).get("name") or package.replace("-", "_")
        found.append((package, lib, manifest.parent.relative_to(root).as_posix()))
    return found


def detect_framework(target: Path) -> Framework | None:
    """The test framework of the project holding `target`, searching upwards."""
    for d in [target, *target.parents]:
        if (d / "foundry.toml").exists():
            return Framework("foundry", d, "test", ".t.sol")
        if (d / "Anchor.toml").exists():
            return Framework(
                "anchor", d, f"{_HARNESS}/tests", ".rs", _anchor_programs(d)
            )
        if any((d / f).exists() for f in ("hardhat.config.ts", "hardhat.config.js")):
            ts = (d / "hardhat.config.ts").exists()
            return Framework("hardhat", d, "test", ".test.ts" if ts else ".test.js")
        if (d / ".git").exists():
            break
    return None


def _example_test(fw: Framework, max_chars: int = 12_000) -> str:
    """One of the project's own tests, so the PoC reuses its fixtures.

    For Anchor, the generated harness crate instead: the project's own tests
    usually need a compiled .so or a validator, which PoCs here do not use.
    """
    if fw.name == "anchor":
        cargo, lib = _harness_files(fw)
        return f"// {_HARNESS}/Cargo.toml\n{cargo}\n// {_HARNESS}/src/lib.rs\n{lib}"
    tests = sorted(
        (fw.root / fw.test_dir).rglob(f"*{fw.suffix}"),
        key=lambda p: -p.stat().st_size,
    )
    if not tests:
        return "(the project has no tests to copy fixtures from)"
    path = tests[0]
    text = path.read_text(encoding="utf-8", errors="replace")[:max_chars]
    return f"// {path.relative_to(fw.root)}\n{text}"


POC_SYSTEM_PROMPT = """\
You are a smart-contract security engineer writing a proof-of-concept test \
for an audit report. The test runs only on a local development chain inside \
the project's own test suite; it never touches a live network.

Two rules you never break:
1. You output ONLY a single JSON object. No prose, no markdown, no code fences \
around it.
2. The test must assert the impact the finding claims (a balance that changed, \
a state that should not be reachable, a call that should not revert or should \
not succeed). A test that only runs the steps without asserting the outcome \
proves nothing.
"""

_FRAMEWORK_TEXT = {
    "foundry": "Foundry (Solidity, forge-std)",
    "hardhat": "Hardhat (TypeScript/JavaScript, mocha)",
    "anchor": "Rust integration test for Anchor programs, run natively in "
    "solana-program-test (in-process: no validator, no compiled .so). Use the "
    "`zeus_poc` harness crate shown below as the example: start the programs "
    "you need with `ProgramTest::new(name, <crate>::ID, "
    "processor!(zeus_poc::<crate>_entry))`, create mints and token accounts "
    "yourself (solana_sdk provides Keypair, Signer, Transaction, "
    "system_instruction), and build instructions with Anchor's `InstructionData` / "
    "`ToAccountMetas` (`<crate>::instruction::X`, `<crate>::accounts::X`). Use "
    "#[tokio::test].",
}

_POC_USER_TEMPLATE = """\
Write one complete {framework} test file that demonstrates the finding below \
on a local deployment set up the way the project's own tests do it (the \
example test shows the fixtures, imports and helpers to reuse).

Requirements:
- One self-contained file, placed at {test_dir}/{filename}. Import paths must \
work from there.
- Deploy and configure everything locally, as the example does. No forking, \
no RPC URLs, no external addresses.
- Assert the impact explicitly. The test passes only if the bug exists.
- Exercise the project's own code: send its instructions or call its public \
functions and contracts. Never re-implement its logic or copy its constants \
into the test - a test that checks its own copy of the math proves nothing \
about the code.

# Output format
Return ONLY this JSON object:
{{"code": "the complete test file"}}

# Finding
{finding}

# Example test from this project
{example}

# Code the finding is about
{code}
"""

_REPAIR_TEMPLATE = """\
The test you wrote did not pass. Fix it and return the complete file again, \
as ONLY this JSON object: {{"code": "the complete test file"}}. If the output \
shows the bug is not reproducible as described, still return your best \
corrected test. It must still call the project's own code (see the rules).

# Your test
{code}

# Output of the test run (last lines)
{output}
"""


_FENCED = re.compile(r"```[\w+-]*\n(.*?)```", re.DOTALL)


def _ask(prompt: str) -> str | None:
    """One model call returning a test file, or None if the reply has none.

    The reply should be {"code": ...}; long code full of quotes and
    backslashes sometimes comes back as invalid JSON, so the largest fenced
    code block is accepted as a fallback.
    """
    raw = llm.complete(POC_SYSTEM_PROMPT, prompt, json_mode=True, role="poc")
    try:
        data = llm.extract_json(raw)
        if (
            isinstance(data, dict)
            and isinstance(data.get("files"), list)
            and data["files"]
        ):
            data = data["files"][0]  # {"files": [{"path": ..., "content": ...}]}
        if isinstance(data, dict):
            for key in ("code", "content"):  # "content" when it names a path too
                code = data.get(key)
                if isinstance(code, str) and code.strip():
                    return code
    except ValueError:
        pass
    blocks = _FENCED.findall(raw)
    if blocks:
        return max(blocks, key=len)
    print(f"    [no test in the reply: {raw[:120]!r}]")
    return None


def _locked_version(root: Path, crate: str, via: str | None = None) -> str | None:
    """A crate's version in Cargo.lock - the one `via` depends on, if given."""
    lock = root / "Cargo.lock"
    if not lock.exists():
        return None
    packages = tomllib.loads(lock.read_text(encoding="utf-8")).get("package", [])
    versions = [p["version"] for p in packages if p["name"] == crate]
    if via:
        for p in packages:
            if p["name"] == via:
                for dep in p.get("dependencies", []):
                    name, _, ver = dep.partition(" ")
                    if name == crate:
                        return ver or (versions[0] if len(versions) == 1 else None)
    if not versions:
        return None
    return max(versions, key=lambda v: [int(x) for x in re.findall(r"\d+", v)])


def _harness_files(fw: Framework) -> tuple[str, str]:
    """The zeus-poc crate's Cargo.toml and src/lib.rs for an Anchor project."""
    root, programs = fw.root, fw.programs or []
    anchor = _locked_version(root, "anchor-lang")
    solana = _locked_version(root, "solana-program", via="anchor-lang")
    test_ver = ".".join(solana.split(".")[:2]) if solana else "*"
    deps = [f'anchor-lang = "={anchor}"' if anchor else 'anchor-lang = "*"']
    spl = _locked_version(root, "anchor-spl")
    if spl:
        deps.append(f'anchor-spl = "={spl}"')
    # Shared workspace libraries (crates/*): PoCs often need their math or types.
    for manifest_path in sorted((root / "crates").glob("*/Cargo.toml")):
        data = tomllib.loads(manifest_path.read_text(encoding="utf-8"))
        package = data.get("package", {}).get("name")
        if package:
            rel = manifest_path.parent.relative_to(root).as_posix()
            deps.append(f'{package} = {{ path = "../{rel}" }}')
    for package, _lib, rel in programs:
        manifest = tomllib.loads(
            (root / rel / "Cargo.toml").read_text(encoding="utf-8")
        )
        feats = (
            ', features = ["no-entrypoint"]'
            if "no-entrypoint" in manifest.get("features", {})
            else ""
        )
        deps.append(f'{package} = {{ path = "../{rel}"{feats} }}')
    deps += [
        f'solana-program-test = "{test_ver}"',
        f'solana-sdk = "{test_ver}"',
        'tokio = { version = "1", features = ["macros", "rt-multi-thread"] }',
    ]
    cargo = (
        f'[package]\nname = "{_HARNESS}"\nversion = "0.0.0"\nedition = "2021"\n'
        "publish = false\n\n[dependencies]\n" + "\n".join(deps) + "\n"
    )
    wrappers = "\n".join(
        f'/// Native entry for `{lib}`: ProgramTest::new("{lib}", {lib}::ID, '
        f"processor!(zeus_poc::{lib}_entry))\n"
        f"pub fn {lib}_entry(program_id: &Pubkey, accounts: &[AccountInfo], "
        f"data: &[u8]) -> ProgramResult {{\n"
        f"    // Anchor ties the accounts' lifetimes together; processor! wants them\n"
        f"    // independent - the usual workaround for native Anchor tests.\n"
        f"    let accounts: &[AccountInfo] = unsafe {{ core::mem::transmute(accounts) }};\n"
        f"    {lib}::entry(program_id, accounts, data)\n}}\n"
        for _package, lib, _rel in programs
    )
    lib_rs = (
        "//! Zeus PoC harness: native entry points for solana-program-test.\n"
        "pub use solana_program_test;\npub use solana_sdk;\n"
        "use anchor_lang::solana_program::{account_info::AccountInfo, "
        "entrypoint::ProgramResult, pubkey::Pubkey};\n\n" + wrappers
    )
    return cargo, lib_rs


def _invoke_shim(root: Path) -> tuple[str, str] | None:
    """A drop-in solana-invoke that CPIs through solana-cpi, or None if unused.

    solana-invoke (used by Anchor 0.32+) calls the CPI syscall directly and
    panics outside the Solana VM, bypassing the stubs solana-program-test
    hooks to run CPIs natively. solana-cpi exposes the same four functions
    with the same types and goes through those stubs.
    """
    version = _locked_version(root, "solana-invoke")
    if not version:
        return None
    info = _locked_version(root, "solana-account-info", via="solana-invoke") or "2"
    cargo = (
        f'[package]\nname = "solana-invoke"\nversion = "{version}"\n'
        f'edition = "2021"\n\n[dependencies]\nsolana-cpi = "{info.split(".")[0]}"\n'
    )
    lib = (
        "//! Zeus PoC shim: native CPIs go through solana-cpi's stubs, which\n"
        "//! solana-program-test intercepts (the real crate panics off-chain).\n"
        "pub use solana_cpi::{\n"
        "    invoke, invoke_signed, invoke_signed_unchecked, invoke_unchecked,\n};\n"
    )
    return cargo, lib


def _setup_anchor(work: Path, fw: Framework) -> None:
    """Add the zeus-poc crate to the copy's workspace (and the CPI shim)."""
    cargo, lib_rs = _harness_files(fw)
    crate = work / _HARNESS
    (crate / "src").mkdir(parents=True, exist_ok=True)
    (crate / "tests").mkdir(exist_ok=True)
    (crate / "Cargo.toml").write_text(cargo, encoding="utf-8")
    (crate / "src/lib.rs").write_text(lib_rs, encoding="utf-8")
    root_manifest = work / "Cargo.toml"
    text = root_manifest.read_text(encoding="utf-8")
    new = re.sub(r"(members\s*=\s*\[)", rf'\1\n    "{_HARNESS}",', text, count=1)
    if new == text:
        raise RuntimeError(
            "Cargo.toml has no [workspace] members list to add the harness to"
        )
    shim = _invoke_shim(fw.root)
    if shim is not None:
        shim_dir = work / "zeus-poc-shims" / "solana-invoke"
        (shim_dir / "src").mkdir(parents=True, exist_ok=True)
        (shim_dir / "Cargo.toml").write_text(shim[0], encoding="utf-8")
        (shim_dir / "src/lib.rs").write_text(shim[1], encoding="utf-8")
        entry = 'solana-invoke = { path = "zeus-poc-shims/solana-invoke" }'
        header = re.compile(r"(?m)^\[patch\.crates-io\][ \t]*$")
        if header.search(new):
            new = header.sub(lambda m: f"{m.group(0)}\n{entry}", new, count=1)
        else:
            new += f"\n[patch.crates-io]\n{entry}\n"
    root_manifest.write_text(new, encoding="utf-8")


def _workspace(fw: Framework, poc_dir: Path) -> Path:
    """A throwaway copy of the project: files copied, heavy folders linked."""
    (poc_dir / "work").mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="zeus-poc-", dir=poc_dir / "work"))
    for item in fw.root.iterdir():
        dest = work / item.name
        if item.name in _SKIPPED:
            continue
        if item.name in _LINKED:
            dest.symlink_to(item, target_is_directory=item.is_dir())
        elif item.is_dir():
            shutil.copytree(
                item,
                dest,
                symlinks=True,
                ignore=shutil.ignore_patterns(*_LINKED, *_SKIPPED),
            )
        else:
            shutil.copy2(item, dest)
    if fw.name == "anchor":
        _setup_anchor(work, fw)
    return work


def _run_test(
    fw: Framework, work: Path, rel_test: str, poc_dir: Path
) -> tuple[bool, str]:
    """Run one test file; return (passed, combined output)."""
    if fw.name == "foundry":
        cmd = ["forge", "test", "--match-path", rel_test, "-vv"]
    elif fw.name == "anchor":
        cmd = ["cargo", "test", "-p", _HARNESS, "--test", Path(rel_test).stem]
    else:
        cmd = ["npx", "hardhat", "test", rel_test]
    runner = shlex.split(os.environ.get("ZEUS_POC_RUNNER", ""))
    env = {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}
    if fw.name == "hardhat":
        env.pop("SOLIDITY_COVERAGE", None)  # hardhat-viem in its normal mode
    if fw.name == "anchor":
        # One build directory for every PoC: the dependency tree compiles once.
        env["CARGO_TARGET_DIR"] = str(poc_dir / "cargo-target")
        env.setdefault("RUSTUP_HOME", str(poc_dir / "rustup"))
        env.setdefault("CARGO_HOME", str(poc_dir / "cargo-home"))
    timeout = int(os.environ.get("ZEUS_POC_TIMEOUT", _TIMEOUTS[fw.name]))
    try:
        proc = subprocess.run(
            runner + cmd,
            cwd=work,
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, f"timed out after {timeout}s"
    except FileNotFoundError as err:
        return False, f"cannot run {cmd[0]}: {err} (set ZEUS_POC_RUNNER?)"
    return proc.returncode == 0, (proc.stdout + "\n" + proc.stderr)


def _tail(text: str, lines: int = 80) -> str:
    return "\n".join(text.strip().splitlines()[-lines:])


def prove(
    finding: Finding,
    index: int,
    fw: Framework,
    codebase: str,
    out_dir: Path,
    poc_dir: Path,
) -> dict:
    """Write, run and repair a PoC for one finding.

    Returns:
        {"status": "PROVEN" | "UNPROVEN", "attempts": n, "file": saved test
        path or None, "output": the last run's output tail}.
    """
    text = " ".join([finding.location, finding.description, *finding.exploit_steps])
    files = files_for_findings(codebase, [text])
    code_ctx = select_files(codebase, files) if files else codebase
    # A Cargo test target name must be a valid identifier.
    stem = f"zeus_poc{index}" if fw.name == "anchor" else f"ZeusPoC{index}"
    filename = f"{stem}{fw.suffix}"
    rel_test = f"{fw.test_dir}/{filename}"
    prompt = _POC_USER_TEMPLATE.format(
        framework=_FRAMEWORK_TEXT[fw.name],
        test_dir=fw.test_dir,
        filename=filename,
        finding=json.dumps(finding.model_dump(exclude={"combines"}), indent=2),
        example=_example_test(fw),
        code=code_ctx,
    )
    code = _ask(prompt)
    output, passed, attempts = "the model returned no test", False, 0
    work = _workspace(fw, poc_dir)
    try:
        while code is not None and attempts <= _REPAIRS:
            attempts += 1
            test_path = work / rel_test
            test_path.parent.mkdir(parents=True, exist_ok=True)
            test_path.write_text(code, encoding="utf-8")
            passed, output = _run_test(fw, work, rel_test, poc_dir)
            if passed and not _ASSERTION.search(code):
                passed, output = False, "the test passed but asserts nothing"
            elif passed and not _runs_project_code(fw, code):
                passed, output = (
                    False,
                    (
                        "the test passed but never runs the project's code (it must "
                        "call the program's instructions or functions, not a copy)"
                    ),
                )
            print(f"    attempt {attempts}: {'pass' if passed else 'fail'}")
            if passed or attempts > _REPAIRS:
                break
            fixed = _ask(_REPAIR_TEMPLATE.format(code=code, output=_tail(output)))
            if fixed is None:
                break  # keep the last test written, so it is still saved
            code = fixed
    finally:
        shutil.rmtree(work, ignore_errors=True)
    saved = None
    if code is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        saved = out_dir / filename
        saved.write_text(code, encoding="utf-8")
    return {
        "status": "PROVEN" if passed else "UNPROVEN",
        "attempts": attempts,
        "file": str(saved) if saved else None,
        "output": _tail(output, 40),
    }


def run_poc(run_path: Path, save: bool, runs_dir: Path, poc_dir: Path) -> None:
    """`zeus --poc RUN.json`: prove the reportable findings of a saved run.

    poc_dir holds the throwaway copies and, for Anchor, the shared Cargo
    build directory and toolchain homes (see the module docstring).
    """
    data = json.loads(run_path.read_text())
    meta = data.get("_meta", {})
    target = Path(meta.get("target", ""))
    fw = detect_framework(target)
    if fw is None:
        raise SystemExit(
            f"error: no Foundry, Hardhat or Anchor project found above {target}."
        )
    try:
        findings = [Finding(**f) for f in data.get("findings", [])]
    except ValidationError as err:
        raise SystemExit(f"error: {run_path} has malformed findings: {err}")
    verdicts = data.get("triage") or [None] * len(findings)
    chosen = [
        (i, f)
        for i, (f, v) in enumerate(zip(findings, verdicts), start=1)
        if f.severity in _MIN_SEVERITY and (v is None or v.get("verdict") == "REPORT")
    ]
    print(
        f"PoC for {len(chosen)} of {len(findings)} finding(s) in {run_path.name} "
        f"({fw.name} project at {fw.root}, poc={llm.ROLE_MODELS['poc']})"
    )
    codebase = load_codebase(str(target), meta.get("lang", "solidity"))
    # One folder per --poc run: a rerun never overwrites earlier tests.
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    out_dir = runs_dir / f"poc-{run_path.stem.removeprefix('run-')}-{stamp}"
    results: dict[str, dict] = {}
    for i, f in chosen:
        print(f"\n[{i}] {f.severity.upper()} {f.title}")
        try:
            results[str(i)] = prove(f, i, fw, codebase, out_dir, poc_dir)
        except llm.UsageLimitError as err:
            print(f"[usage limit hit — stopping] {err}")
            break
        r = results[str(i)]
        print(f"    {r['status']} after {r['attempts']} attempt(s) -> {r['file']}")
    proven = sum(r["status"] == "PROVEN" for r in results.values())
    print(f"\n{proven}/{len(results)} finding(s) PROVEN")
    print(llm.format_usage())
    if save:
        out_dir.mkdir(parents=True, exist_ok=True)
        report = {"run": str(run_path), "framework": fw.name, "results": results}
        report["usage"] = llm.usage_by_role()
        (out_dir / "results.json").write_text(json.dumps(report, indent=2))
        print(f"Saved PoC results to {out_dir / 'results.json'}")
