//! Fixtures shared by the map and set integration tests.

/// A key that compares by `key` alone, so `tag` shows which of several equal keys was kept.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tagged {
    pub key: u8,
    pub tag: usize,
}

impl PartialEq for Tagged {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key
    }
}

impl Eq for Tagged {}

impl PartialOrd for Tagged {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Tagged {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.key.cmp(&other.key)
    }
}

pub(crate) const fn tagged(key: u8, tag: usize) -> Tagged {
    Tagged { key, tag }
}

/// Helper function to generate deterministic pseudo-random keys using LCG.
pub(crate) fn random_keys_deterministic(n: usize) -> Vec<i64> {
    let mut keys = Vec::with_capacity(n);
    let mut x: u64 = 12345; // Fixed seed for reproducibility
    for _ in 0..n {
        x = x.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
        keys.push((x >> 33).cast_signed());
    }
    keys
}
