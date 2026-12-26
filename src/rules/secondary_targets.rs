//! VERA-only `SecondaryTargets=` TechnoType mask.
//!
//! Stock weapon selection decides between slots 0 and 1 from target class
//! (naval, anti-air, ground, cell type). `SecondaryTargets=` lets a mod name
//! additional target classes for which slot 1 is selected, after every stock
//! arm has had its chance. An absent/empty key keeps the stock ladder exactly.

/// Parsed `SecondaryTargets=` token set. Empty means no extra target classes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
pub struct SecondaryTargetMask(u16);

impl SecondaryTargetMask {
    pub const INFANTRY: Self = Self(1 << 0);
    pub const VEHICLES: Self = Self(1 << 1);
    pub const NAVAL: Self = Self(1 << 2);
    pub const SUBMERGED: Self = Self(1 << 3);
    pub const AIRCRAFT: Self = Self(1 << 4);
    pub const BUILDINGS: Self = Self(1 << 5);
    pub const LAND: Self = Self(1 << 6);
    pub const WATER: Self = Self(1 << 7);
    pub const CELLS: Self = Self(1 << 8);
    pub const ALL: Self = Self(1 << 9);

    pub const EMPTY: Self = Self(0);

    /// Parse a comma-separated token list. Whitespace is trimmed, matching is
    /// ASCII case-insensitive, and unknown or empty tokens are ignored.
    pub fn parse(raw: &str) -> Self {
        let mut mask = Self::EMPTY;
        for token in raw.split(',') {
            let token = token.trim();
            if token.is_empty() {
                continue;
            }
            let bit = if token.eq_ignore_ascii_case("infantry") {
                Self::INFANTRY
            } else if token.eq_ignore_ascii_case("vehicles") {
                Self::VEHICLES
            } else if token.eq_ignore_ascii_case("naval") {
                Self::NAVAL
            } else if token.eq_ignore_ascii_case("submerged") {
                Self::SUBMERGED
            } else if token.eq_ignore_ascii_case("aircraft") {
                Self::AIRCRAFT
            } else if token.eq_ignore_ascii_case("buildings") {
                Self::BUILDINGS
            } else if token.eq_ignore_ascii_case("land") {
                Self::LAND
            } else if token.eq_ignore_ascii_case("water") {
                Self::WATER
            } else if token.eq_ignore_ascii_case("cells") {
                Self::CELLS
            } else if token.eq_ignore_ascii_case("all") {
                Self::ALL
            } else {
                continue;
            };
            mask.0 |= bit.0;
        }
        mask
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }

    #[inline]
    pub const fn bits(self) -> u16 {
        self.0
    }
}

impl std::ops::BitOr for SecondaryTargetMask {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self {
        Self(self.0 | rhs.0)
    }
}

#[cfg(all(test, tests_rules_o_z))]
mod tests {
    use super::SecondaryTargetMask;

    #[test]
    fn secondary_targets_parser_defaults_and_unknown_tokens() {
        assert!(SecondaryTargetMask::default().is_empty());
        assert!(SecondaryTargetMask::parse("").is_empty());
        assert!(SecondaryTargetMask::parse(" , , ").is_empty());
        assert!(SecondaryTargetMask::parse("frogs,unknown, ,").is_empty());
    }

    #[test]
    fn secondary_targets_parser_is_case_and_whitespace_insensitive() {
        let mask = SecondaryTargetMask::parse("  Naval , SUBMERGED, aircraft ,Buildings ");
        assert_eq!(
            mask,
            SecondaryTargetMask::NAVAL
                | SecondaryTargetMask::SUBMERGED
                | SecondaryTargetMask::AIRCRAFT
                | SecondaryTargetMask::BUILDINGS
        );
    }

    #[test]
    fn secondary_targets_parser_reads_every_token() {
        let cases = [
            ("infantry", SecondaryTargetMask::INFANTRY),
            ("vehicles", SecondaryTargetMask::VEHICLES),
            ("naval", SecondaryTargetMask::NAVAL),
            ("submerged", SecondaryTargetMask::SUBMERGED),
            ("aircraft", SecondaryTargetMask::AIRCRAFT),
            ("buildings", SecondaryTargetMask::BUILDINGS),
            ("land", SecondaryTargetMask::LAND),
            ("water", SecondaryTargetMask::WATER),
            ("cells", SecondaryTargetMask::CELLS),
            ("all", SecondaryTargetMask::ALL),
        ];
        for (token, bit) in cases {
            assert_eq!(SecondaryTargetMask::parse(token), bit, "{token}");
        }
        let combined = SecondaryTargetMask::parse(
            "infantry,vehicles,naval,submerged,aircraft,buildings,land,water,cells,all",
        );
        for (_, bit) in cases {
            assert!(combined.contains(bit));
        }
    }
}
