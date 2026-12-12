//! Reusable core for the `devlex` CLI. Keep logic here; `src/main.rs` stays a
//! thin entry point so behaviour is reachable from `cargo test`.

/// Crate version, compiled in at build time.
pub fn version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_not_empty() {
        assert!(!version().is_empty());
    }
}
