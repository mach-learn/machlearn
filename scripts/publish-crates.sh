#!/usr/bin/env bash
# Publishes every workspace crate to crates.io in dependency order.
#
# Safe by default: without --yes this only runs pre-flight checks and
# `cargo publish --dry-run` for each crate. Pass --yes to actually publish.
#
# Usage:
#   scripts/publish-crates.sh              # dry run (safe, default)
#   scripts/publish-crates.sh --yes        # publish for real
#   scripts/publish-crates.sh --yes --allow-dirty --skip-tests
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DRY_RUN=true
ALLOW_DIRTY=false
SKIP_TESTS=false
for arg in "$@"; do
  case "$arg" in
    --yes) DRY_RUN=false ;;
    --allow-dirty) ALLOW_DIRTY=true ;;
    --skip-tests) SKIP_TESTS=true ;;
    *) echo "Unknown argument: $arg" >&2; exit 1 ;;
  esac
done

log() { printf '\n\033[1;34m==>\033[0m %s\n' "$1"; }
fail() { printf '\033[1;31merror:\033[0m %s\n' "$1" >&2; exit 1; }

# Waves reflect the internal dependency graph: each wave may only depend on
# crates published in an earlier wave, so it's safe to publish everything
# within a wave without waiting between them.
WAVE_1=(core)
WAVE_2=(preprocessing)
WAVE_3=(linear metrics model-selection trees)
WAVE_4=(unsupervised)

# crates.io rate-limits the publish endpoint and returns 429 if crates are
# published back-to-back; space real publishes out by this many seconds.
PUBLISH_DELAY_SECONDS=60
PUBLISHED_ONE_ALREADY=false

crate_name_for_dir() {
  case "$1" in
    core) echo machlearn-core ;;
    preprocessing) echo machlearn-preprocessing ;;
    linear) echo machlearn-linear ;;
    metrics) echo machlearn-metrics ;;
    model-selection) echo machlearn-model-selection ;;
    trees) echo machlearn-trees ;;
    unsupervised) echo machlearn-unsupervised ;;
    machlearn) echo machlearn ;;
  esac
}

# Internal (machlearn-*) dependencies per crate, used to decide whether a
# `cargo publish --dry-run` can actually resolve right now: dry-run always
# checks path deps against the *live* registry, so it fails until the
# dependency has actually been published for real, not just packaged.
internal_deps_for() {
  case "$1" in
    core) echo "" ;;
    preprocessing) echo "machlearn-core" ;;
    linear|metrics|model-selection|trees) echo "machlearn-core" ;;
    unsupervised) echo "machlearn-core machlearn-preprocessing" ;;
    machlearn) echo "machlearn-core machlearn-preprocessing machlearn-linear machlearn-metrics machlearn-model-selection machlearn-trees machlearn-unsupervised" ;;
  esac
}

# --- pre-flight checks ------------------------------------------------

log "Pre-flight checks"

command -v cargo >/dev/null || fail "cargo not found on PATH"
command -v curl >/dev/null || fail "curl not found on PATH"

if [ ! -f "$HOME/.cargo/credentials.toml" ] && [ -z "${CARGO_REGISTRY_TOKEN:-}" ]; then
  fail "no crates.io credentials found (run 'cargo login' or set CARGO_REGISTRY_TOKEN)"
fi

if [ "$ALLOW_DIRTY" = false ] && [ -n "$(git status --porcelain)" ]; then
  fail "working tree is dirty; commit your changes first or pass --allow-dirty"
fi

VERSION=$(awk -F'"' '/^\[workspace.package\]/{f=1} f && /^version/{print $2; exit}' Cargo.toml)
[ -n "$VERSION" ] || fail "could not read version from [workspace.package] in Cargo.toml"
log "Publishing version $VERSION for all crates"

for dir in "${WAVE_1[@]}" "${WAVE_2[@]}" "${WAVE_3[@]}" "${WAVE_4[@]}"; do
  crate_version=$(awk -F'"' '/^\[package\]/{f=1} f && /^version.workspace/{exit} f && /^version *=/{print $2; exit}' "crates/$dir/Cargo.toml")
  if [ -n "$crate_version" ] && [ "$crate_version" != "$VERSION" ]; then
    fail "crates/$dir declares version $crate_version, expected $VERSION (inherited versions are fine, explicit mismatches are not)"
  fi
done

if [ "$SKIP_TESTS" = false ]; then
  log "Running full test suite (cargo test --workspace --all-features)"
  cargo test --workspace --all-features
else
  log "Skipping tests (--skip-tests passed)"
fi

# --- helpers ------------------------------------------------------------

crate_version_live() {
  local name="$1" version="$2"
  local code
  code=$(curl -s -o /dev/null -w '%{http_code}' -A publish-crates.sh \
    "https://crates.io/api/v1/crates/$name/$version")
  [ "$code" = "200" ]
}

wait_for_propagation() {
  local name="$1" version="$2" timeout="${3:-300}" waited=0
  log "Waiting for $name@$version to appear on crates.io"
  until crate_version_live "$name" "$version"; do
    if [ "$waited" -ge "$timeout" ]; then
      fail "timed out after ${timeout}s waiting for $name@$version to be indexed"
    fi
    sleep 5
    waited=$((waited + 5))
  done
  log "$name@$version is live"
}

publish_one() {
  local dir="$1"
  local name
  name=$(crate_name_for_dir "$dir")
  local path
  if [ "$dir" = "machlearn" ]; then
    path="."
  else
    path="crates/$dir"
  fi

  log "Checking $name@$VERSION"
  if crate_version_live "$name" "$VERSION"; then
    echo "$name@$VERSION is already published, skipping."
    return 0
  fi

  local deps_ready=true
  for dep in $(internal_deps_for "$dir"); do
    if ! crate_version_live "$dep" "$VERSION"; then
      deps_ready=false
    fi
  done

  if [ "$deps_ready" = true ]; then
    log "Dry-run verifying $name"
    (cd "$path" && cargo publish --dry-run)
  else
    echo "Skipping dry-run verify for $name: an internal dependency isn't live on crates.io yet (expected until earlier waves are actually published)"
  fi

  if [ "$DRY_RUN" = true ]; then
    echo "[dry-run] would publish $name@$VERSION here"
    return 0
  fi

  if [ "$PUBLISHED_ONE_ALREADY" = true ]; then
    log "Waiting ${PUBLISH_DELAY_SECONDS}s before the next publish (crates.io rate-limits back-to-back publishes with HTTP 429)"
    sleep "$PUBLISH_DELAY_SECONDS"
  fi

  log "Publishing $name for real"
  (cd "$path" && cargo publish)
  PUBLISHED_ONE_ALREADY=true
  wait_for_propagation "$name" "$VERSION"
}

# --- publish in dependency order ----------------------------------------

for dir in "${WAVE_1[@]}"; do publish_one "$dir"; done
for dir in "${WAVE_2[@]}"; do publish_one "$dir"; done
for dir in "${WAVE_3[@]}"; do publish_one "$dir"; done
for dir in "${WAVE_4[@]}"; do publish_one "$dir"; done
publish_one machlearn

# --- final cross-check ---------------------------------------------------

if [ "$DRY_RUN" = true ]; then
  log "Dry run complete: all $((${#WAVE_1[@]} + ${#WAVE_2[@]} + ${#WAVE_3[@]} + ${#WAVE_4[@]} + 1)) crates packaged/verified where possible. Re-run with --yes to publish for real."
  exit 0
fi

log "Final verification"
ALL_CRATES=(machlearn-core machlearn-preprocessing machlearn-linear machlearn-metrics machlearn-model-selection machlearn-trees machlearn-unsupervised machlearn)
FAILED=false
for name in "${ALL_CRATES[@]}"; do
  if crate_version_live "$name" "$VERSION"; then
    printf '  %-28s %s  \033[1;32mOK\033[0m\n' "$name" "$VERSION"
  else
    printf '  %-28s %s  \033[1;31mMISSING\033[0m\n' "$name" "$VERSION"
    FAILED=true
  fi
done

if [ "$FAILED" = true ]; then
  fail "not all crates are live at $VERSION; see table above"
fi

log "All crates published successfully at $VERSION."
