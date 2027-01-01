# Contributing

Thanks for your interest in contributing to `wabi_tree`!

## How decisions are made (technical merit)

All discussions and changes are evaluated on technical merit: correctness, tests,
clarity, performance, API design, maintainability, and documentation. Decisions
are not based on who proposes a change. Please keep threads focused on the work
at hand and support claims with evidence (tests, benchmarks, minimal repros, or
references).

## Repository layout

- `src/`: the library.
- `tests/`: tests that use only the public API.
- `benches/`: Criterion benchmarks.
- `docs/rust-guidelines.txt`: the coding guidelines this project follows.

Package metadata, dependency versions, and lints live in `Cargo.toml`.

## Setup

You need [rustup](https://rustup.rs) and these toolchains and tools:

```sh
rustup toolchain install stable nightly
rustup toolchain install 1.88                   # the MSRV: `rust-version` in Cargo.toml
rustup component add llvm-tools-preview miri rust-src --toolchain nightly
cargo install --locked cargo-nextest cargo-llvm-cov cargo-deny cargo-hack
cargo install --locked cargo-outdated bacon      # optional
cargo install --locked cargo-codspeed            # optional: only CI needs it
```

## Checking your change

Run `./build.sh` before opening a pull request. CI runs the same script, step by
step, so a clean local run means the same commands pass in CI. You can also run
single steps:

```sh
./build.sh lint doc       # clippy and rustdoc, warnings are errors
./build.sh features       # every combination of features builds (cargo-hack)
./build.sh test           # nextest + doctests on stable
./build.sh test beta      # ... or on another toolchain
./build.sh cov            # instrumented test run, writes lcov.info
./coverage.sh             # open the HTML coverage report from the last run
./build.sh miri_stacked miri_tree   # undefined-behavior checks under both aliasing models
./build.sh bench          # Criterion benchmarks (not part of the default run)
```

The full list of steps is at the top of `build.sh`. For a watch loop, run `bacon`:
`t` runs nextest, `T` runs the doctests.

## Benchmarks

Benchmarks live in `benches/` and use [Criterion](https://docs.rs/criterion) (through
`codspeed-criterion-compat`, imported as `criterion`), measuring wall-clock time next to `BTreeMap` and
`BTreeSet`. To judge a change, compare it with a baseline saved on `main`, and trust a difference only if
the `BTreeMap` numbers, which your change can't affect, stay put:

```sh
cargo bench --bench crud_benchmarks -- --save-baseline main map_insert   # on main
cargo bench --bench crud_benchmarks -- --baseline main map_insert        # on your branch
```

In CI, [CodSpeed](https://codspeed.io) runs the insert, lookup and removal benchmarks in simulation mode and flags
regressions against `main`. PRs from forks skip it.

## What we look for

### Correctness and tests

- Bug fixes include a regression test when reasonable.
- New behavior comes with tests for its edge cases (empty trees, small trees, off-by-one ranks, etc.).
- Prefer property tests (`proptest`) where an invariant can be stated.
- Tests that only use the public API go under `tests/`, not in `mod tests`.
- Tests check behavior, not restated constants or a copy of the implementation.

### Style and lints

- Formatting is enforced by `rustfmt`, and clippy warnings are errors.
- The lint set in `Cargo.toml` follows the guidelines. Project-specific changes go
  only under the "custom opt-outs / opt-ins" markers, each with a reason.
- Override a lint locally with `#[expect(..., reason = "...")]`, not `#[allow]`.
- `unsafe` needs a reason. Every block has a `// SAFETY:` comment, and `tests/miri.rs` covers every path.

### Performance

Performance matters:

- Avoid unnecessary allocations and cloning.
- Prefer iterator-friendly APIs when possible.
- If you change algorithms or invariants, include benchmarks or reasoning. For
  profiling, build with `cargo build --profile profiling` (release plus debug info).

### Public API

- Changes to the public API should be clearly motivated and documented.
- Every public item has documentation; consider adding an example.

## Commit and PR guidance

- Keep PRs focused (one logical change).
- Include a clear description:
  - What changed and why
  - How it was tested
  - Any trade-offs

## Release-related changes

If your PR is intended to ship in the next release, please also:

- Note whether it is breaking/change/add/fix/perf/docs.
- Add an entry under `[Unreleased]` in `CHANGELOG.md`.

## Security issues

Please do not open public issues for security vulnerabilities. Follow the instructions in `SECURITY.md`.
