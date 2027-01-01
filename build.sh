#!/usr/bin/env bash
# Local pre-push gate and CI entry point: every CI check job runs steps of this script, so a
# clean `./build.sh` locally means the same commands pass in CI.
#
#   ./build.sh             all local steps (default)
#   ./build.sh <step>...   just those steps, in order
#
# Steps: outdated fmt lint features doc msrv test [toolchain] release miri_stacked miri_tree cov deny
# package bench codspeed
# (`test`, `bench` and `codspeed` are not part of `all`. `test` takes a toolchain, so run it on its own.)
set -euo pipefail
cd "$(dirname "$0")"

# The MSRV is declared once, as `rust-version` in [package].
MSRV="$(sed -n 's/^rust-version *= *"\(.*\)"/\1/p' Cargo.toml)"
[[ -n "$MSRV" ]] || { echo "build.sh: no rust-version found in Cargo.toml" >&2; exit 1; }

# The nightly that Miri and coverage run on. CI pins it, so a bad nightly can't block merges or releases.
NIGHTLY="${NIGHTLY:-nightly}"

# Locally, cap nextest at the four cores a CI runner has: a Miri test pins one each, and using every core is loud.
# Override with NEXTEST_TEST_THREADS=N ./build.sh.
if [[ -z "${CI:-}" ]]; then
  export NEXTEST_TEST_THREADS="${NEXTEST_TEST_THREADS:-4}"
fi

# Advisory only: report outdated direct dependencies without failing the build.
step_outdated() {
  if command -v cargo-outdated >/dev/null; then
    echo "Checking for outdated dependencies:"
    cargo outdated --workspace --root-deps-only || true
  fi
}

# Format in place locally; only verify in CI.
step_fmt() {
  if [[ -n "${CI:-}" ]]; then
    cargo +stable fmt --all -- --check
  else
    cargo +stable fmt --all
  fi
}

# Warnings are errors only on stable (lint, doc). The MSRV and beta test runs gate on "builds and
# tests pass", so lint drift between toolchains cannot break CI.
step_lint() {
  cargo +stable clippy --locked --workspace --all-targets --all-features -- -Dwarnings
}

# M-FEATURES-ADDITIVE: every combination of features must build; the other steps only use `--all-features`.
# This is also the step that enforces `unused_dependencies`, which cargo skips under `--all-targets`.
# No `--all-targets`: dev-dependencies can switch on features and hide a broken combination.
# Combinations double with each feature; if this gets slow, limit it with `--depth 2`.
step_features() {
  cargo +stable hack check --locked --workspace --feature-powerset
}

step_doc() {
  RUSTDOCFLAGS="-Dwarnings" cargo +stable doc --locked --workspace --no-deps --all-features
}

# Fast local check that the declared rust-version builds. CI goes further and runs the full test
# suite on the MSRV (`test <msrv>` in the matrix).
step_msrv() {
  cargo "+${MSRV}" check --locked --workspace --all-targets --all-features
}

# nextest does not run doctests, so they get their own pass.
run_tests() {
  cargo "$1" nextest run --locked --all-features --workspace "${@:2}"
  cargo "$1" test --doc --locked --all-features --workspace "${@:2}"
}

step_test() {
  run_tests "+${1:-stable}"
}

# Release builds drop debug assertions and overflow checks, so run the suite there too. Warnings are errors here because
# `lint` only sees the dev profile. Plain LTO settings: these tests don't need [profile.release]'s slow fat-LTO links.
step_release() {
  RUSTFLAGS="-Dwarnings" CARGO_PROFILE_RELEASE_LTO=false CARGO_PROFILE_RELEASE_CODEGEN_UNITS=16 \
    run_tests +stable --release
}

# Undefined-behavior checks of the unsafe code paths, one step per aliasing model. Miri is single-threaded; nextest
# runs each test in its own process to spread them across cores. `default-miri` is nextest's own profile for Miri: the
# `ci` profile would kill the slowest tests.
run_miri() {
  MIRIFLAGS="$1" cargo "+${NIGHTLY}" miri nextest run --locked --profile default-miri --test miri
}

step_miri_stacked() {
  run_miri ""
}

step_miri_tree() {
  run_miri -Zmiri-tree-borrows
}

# Single instrumented test pass: llvm-cov builds the dev profile, so overflow-checks and
# debug_assert! are active. nextest and doctest profiles feed one report (lcov.info for Codecov).
step_cov() {
  cargo "+${NIGHTLY}" llvm-cov clean --workspace
  cargo "+${NIGHTLY}" llvm-cov nextest --no-report --locked --all-features --workspace --branch
  cargo "+${NIGHTLY}" llvm-cov --doc --no-report --locked --all-features --workspace --branch
  cargo "+${NIGHTLY}" llvm-cov report --doctests --branch --lcov --output-path lcov.info
  cargo "+${NIGHTLY}" llvm-cov report --doctests --branch
}

# Advisories (RustSec), licenses, bans and sources; policy in deny.toml.
step_deny() {
  cargo deny --locked check
}

# Verify each published crate builds from its `include` list. Locally the tree is usually dirty.
step_package() {
  if [[ -n "${CI:-}" ]]; then
    cargo +stable package --locked --workspace --quiet
  else
    cargo +stable package --locked --workspace --quiet --allow-dirty
  fi
}

# Local Criterion benchmarks. Too slow and noisy for `all`.
step_bench() {
  cargo +stable bench --locked
}

# CI only: build the benches for CodSpeed's simulation instrument; CodSpeedHQ/action then runs them.
# The mode must match the action's `mode` input. Only `crud_benchmarks`: CodSpeed skips `entry_benchmarks`, which time
# themselves with `iter_custom`, and the million-element trees of `iter_benchmarks` are slow to simulate.
step_codspeed() {
  cargo +stable codspeed build --locked --bench crud_benchmarks -m simulation
}

# `cov` doubles as the local test run, so `all` does not also run `test`.
step_all() {
  step_outdated
  step_fmt
  step_lint
  step_features
  step_doc
  step_msrv
  step_release
  step_miri_stacked
  step_miri_tree
  step_cov
  step_deny
  step_package
}

if [[ -t 1 ]]; then
  clear
fi

if [[ $# -eq 0 ]]; then
  set -- all
fi

case "$1" in
  test)
    shift
    [[ $# -le 1 ]] || { echo "build.sh: \`test\` takes one toolchain and runs on its own" >&2; exit 2; }
    step_test "$@"
    ;;
  *)
    for step in "$@"; do
      if ! declare -F "step_${step}" >/dev/null; then
        echo "build.sh: unknown step '${step}'" >&2
        grep -A1 '^# Steps:' "$0" >&2
        exit 2
      fi
      "step_${step}"
    done
    ;;
esac
echo
