# AGENTS.md

DevLex is a Rust developer-tooling CLI, published as a binary (`devlex`) over a reusable
library (`devlex::*`). The tree was initialized on 2026-12-11 from nothing, so the scaffold
below is the whole spec: the first substantive commit defines the tool's scope, and this
file is expected to change with it.

## Layout

- `src/lib.rs` — all logic lives here behind `pub` items, so `cargo test` can reach it.
- `src/main.rs` — argument parsing and output only; keep it a thin wrapper.
- `Cargo.toml` — package metadata, edition 2024, `rust-version = "1.85"`, zero dependencies.
- `Cargo.lock` — committed on purpose: this is a binary crate, so the lockfile is build input.

## Build and test

Run from the repo root. Each command was executed on this machine (cargo 1.100.1,
rustc 1.100.1, clippy 0.1.100, rustfmt 1.11.0) and passed:

```bash
cargo build                                  # compile bin + lib
cargo test                                   # unit tests + doctests
cargo clippy --all-targets -- -D warnings    # lint
cargo fmt --check                            # formatting
./target/debug/devlex                        # smoke test -> prints "devlex 0.1.0"
```

The **gate** is all four of build/test/clippy/fmt green. Quote the command and its result
when reporting work; a change is done when the gate passes, not when it compiles.

## Conventions

- Land behaviour as a `pub` fn in `src/lib.rs` with a `#[cfg(test)] mod tests` case beside
  it, then call it from `src/main.rs`. Logic with no unit test is unfinished work.
- Prefer std. When a crate is genuinely needed, add it with a one-line note on what it buys.
- Bump `edition` and `rust-version` together, and only when a real feature needs the bump.
- Keep `main.rs` free of business logic; if a function needs a test, it belongs in the lib.
- Document public items with `///` — that is what makes `cargo doc` and doctests useful.

## Known pitfalls

- **`TMPDIR` is read-only here.** `/mnt/data/tmp/lanshi` is mounted read-only, so the doctest
  stage of `cargo test` dies with `ReadOnlyFilesystem`. Fix per shell:

  ```bash
  export TMPDIR="$PWD/target/tmp" && mkdir -p "$TMPDIR"
  ```

  Git needs the same fix: with the default `TMPDIR`, `git commit` dies with
  `unable to create temporary file: Read-only file system`. Export it before any
  git write.

- `cargo test` runs bin, lib, and doctest stages separately; `cargo test --lib` passes while
  the doctest stage can still fail, so run the plain command.
- `target/` is gitignored, so a missing `./target/debug/devlex` means the build was skipped,
  not that the binary is broken.
- Bin and lib share the name `devlex`: `devlex::version()` resolves from `main.rs` with no
  `extern crate` line. Don't "fix" that by renaming the lib.
- The repo is initialized with `origin` = `git@github.com:lanshi17/DevLex.git` (branch `master`).
- **Plain `ssh` fails here**: `/etc/ssh/ssh_config.d` is owned by `nobody:nogroup`, so `ssh` exits
  with `Bad owner or permissions ...` before reading the key. Git over SSH needs the user config
  explicitly: `GIT_SSH_COMMAND="ssh -F ~/.ssh/config" git push -u origin master`.
