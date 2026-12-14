# TODO

Working roadmap for Zeus. Tick items as they land and note the commit.

## Goal

Find bug-bounty-worthy vulnerabilities in smart contracts, Solana/Rust
programs first and Solidity second, within a Claude Pro/Max subscription's
5-hour usage window, and back every reported finding with evidence: a
verified triage verdict and, where possible, a passing PoC.

How progress is judged:

- **Recall:** known bugs found, on past contests with public reports (see
  [Benchmarks](#benchmarks)).
- **Precision:** REPORT verdicts that are real, and known-valid findings that
  aren't dropped.
- **Cost:** usage per run, measured in list-price dollars.

## Next

- [ ] README: write the Features section (still "TBD"): the pipeline in order,
  with measured numbers.
- [ ] Run a real `--specialists` run that pauses and resumes end to end, after
  a usage-window reset.
- [ ] Falsifier pass (from Plumb's `review_falsifier`): one call per REPORT
  finding whose only job is to disprove it (initialization done atomically,
  caller trusted, a check elsewhere blocks it). Target: the "first caller of
  `init_*`" false REPORTs seen on Orderly and Jupiter Lend.
- [ ] Blind PoC replay (from Plumb's `review_attack_validator`): rerun a PROVEN
  test in a fresh copy, plus a flipped-assertion run, so a test that passes
  for the wrong reason is caught.

## Later

- [ ] Evidence receipts: each PROVEN result records the test's hash, the
  codebase hash and the toolchain versions.
- [ ] Report writer: a per-platform draft (Immunefi, Code4rena, Sherlock) from
  PROVEN findings, with the PoC attached.
- [ ] Past-findings library: index the Code4rena/Sherlock reports we already
  parse and feed similar bugs to the lanes per protocol type.
- [ ] Fork PoCs against live deployments (Foundry `--fork-url`, read-only RPC),
  together with a config cross-check (deploy scripts vs. setters vs. on-chain
  values).
- [ ] Rust lane: cross-chain messaging questions (which LayerZero options are
  set when sending, ordering, nonces). Orderly's M-1 is never found.
- [ ] Triage: outside roles (e.g. token owners) still read as "operator
  malicious" (SecondSwap M-04); most verdicts land on DOWNGRADE because triage
  rates impact below the judge.
- [ ] Lane recall gaps that remain (SecondSwap M-09, M-10, M-18/M-20, M-19).
- [ ] A `contest` triage rule set next to `bounty` (honest-admin side effects
  pay as Medium in contests).
- [ ] More `--scope` platforms beyond Immunefi.
- [ ] Anchor PoCs that need a protocol's full initialization: native
  `solana-program-test` can't rebuild it yet; the alternative is the real
  toolchain (compiled programs in LiteSVM), which needs Agave installed.

## Known limitations

- A codebase over 400k characters doesn't fit one run. Run Zeus per program or
  per directory (e.g. Jupiter Lend `programs/liquidity`, `programs/vaults`).
- `--coverage` showed no recall gain on SecondSwap. It stays opt-in.
- Old contest repos without a `Cargo.lock` don't build for Anchor PoCs (yanked
  crates, 2024-vs-2026 dependency mixes).
- Results vary from run to run: compare 3 runs per arm, not 1.
- The PoC cache (`target/poc-cache`, about 6 GB) can't be moved once
  toolchains are installed in it (Nix's `rustup` writes absolute paths).

## Benchmarks

Known bugs (High + Medium) found in the final findings, averaged over runs.

| Target | Known bugs | Language | Latest result |
| --- | --- | --- | --- |
| SecondSwap (C4 2024-12) | 23 | Solidity | 13.7 avg with the lifecycle questions (was 11.3) |
| Phi (C4 2024-08) | 15 | Solidity | 6.5 avg |
| WOOFi Solana (Sherlock 2024-08) | 5 | Rust/Anchor | 3.3 avg |
| Orderly Solana vault (Sherlock 2024-09) | 3 | Rust/Anchor | 2.0 avg |
| Jupiter Lend (C4 2026-02) | 3 | Rust/Anchor | 0 (hunt); PoC: M-02 proven once |

PoC: SecondSwap (Hardhat) 2/2 PROVEN; Jupiter Lend (Anchor, native) logic bugs
only.

## Done

- [x] Pause before the usage limit, from the CLI's window status (`6d9a95c`)
- [x] Checkpoint `--specialists` runs; `--resume`, `--wait`, always save
  (`d2f33fb`)
- [x] Anchor PoCs with CPIs (`solana-invoke` shim); one folder per PoC run
  (`7956900`)
- [x] `--poc`: locally run PoC tests for Foundry, Hardhat and Anchor (`851bf54`)
- [x] Triage verdicts from verified facts, with rules as data (`0d1d5ae`)
- [x] Lifecycle lane: gates, one-way settings, split-off progress (`f59177d`)
- [x] Read Hardhat coverage reports correctly (`00054d1`)
- [x] `--coverage`: point the lanes at untested code (`cdedf5f`)
- [x] Chaining: findings that combine into a more severe one (`7e49052`)
- [x] `--upstream`: focus hunting on what a fork changed (`8065018`)
- [x] Judge: no drops because a trusted role triggers the bug (`ff9a38a`)
- [x] Judge accounts for every lane finding (`39a7df0`)
