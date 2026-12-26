//! The rules digest's later parts: one entry each, folded after the inline
//! parts of [`RuleSet::simulation_config_hash`], in table order.
//!
//! A rule key that changes what a match plays enters the digest, so peers and
//! saves that read it differently do not start or load together. A new key
//! takes its declaration, its reader and one [`DigestPart`] at the end of
//! [`LATER_PARTS`]. Everything else follows from that entry: the digest folds
//! it, and a save written before it existed still loads (see
//! [`RuleSet::matches_save_without_newest_parts`]). The inline parts stay
//! where they are: moving one would change every digest.

use std::hash::{Hash, Hasher};

use crate::util::state_hasher::StateHasher;

use super::super::general::{
    DROPSHIP_COUNTDOWN_DEFAULT, DROPSHIP_START_COUNTDOWN_DEFAULT, DropshipDeliveryMode,
};
use super::super::{RadiationRules, RuleSet};

/// One later part of the rules digest.
#[allow(dead_code, reason = "only the key probe test reads `keys`")]
pub(in crate::rules) struct DigestPart {
    /// Folded before the part's first value: unique, ending in its version
    /// (`-v1`).
    pub tag: &'static str,
    /// The save layout this build wrote when the part was added, the newest
    /// in the save history (`sim::snapshot::migration::history`). A save
    /// written in that layout before the part existed does not fold it. When
    /// the same change also changes the save layout, name the new layout.
    pub under: u32,
    /// The keys whose values the part folds, as their readers ask for them.
    pub keys: &'static [&'static str],
    /// Folds the part's values. Rules that leave its keys at their defaults
    /// fold nothing, so they keep the digest they had before the part, and a
    /// part folds only while the extension that reads its keys plays.
    pub fold: fn(&RuleSet, &mut PartHasher<'_>),
}

/// The later parts, oldest first. Append only: every entry folds into the
/// digest peers and saves compare.
pub(in crate::rules) const LATER_PARTS: &[DigestPart] = &[
    DigestPart {
        tag: "phobos-radiation-building-damage-max-count-v1",
        under: 0xE6BC_4DF9,
        keys: &["RadBuildingDamageMaxCount"],
        fold: fold_radiation_building_damage_max_count,
    },
    DigestPart {
        tag: "vera-dropship-loadout-v1",
        under: 0x9105_1694,
        keys: &[
            "DropshipLoadout.StartingDropships",
            "DropshipLoadout.Money",
            "DropshipLoadout.CostMultiplier",
            "DropshipLoadout.OpenAtStart",
            "DropshipLoadout.AddUnusedMoneyToPlayer",
            "DropshipCount",
            "DropshipMoney",
            "DropshipCostMultiplier",
            "DropshipOpenAtStart",
            "DropshipAddUnusedMoney",
            "DropshipAllowableUnits",
            "DropshipAllowableUnitMaximums",
            "Dropship1FixedUnits",
            "Dropship2FixedUnits",
            "Dropship3FixedUnits",
            "Dropship1InitialUnits",
            "Dropship2InitialUnits",
            "Dropship3InitialUnits",
            "DropshipCarriers",
            "DropshipCarrierSizeLimit",
            "DropshipWait",
            "DropshipCountdown",
            "DropshipStartCountdown",
            "DropshipDelivery",
        ],
        fold: fold_dropship_loadout,
    },
    DigestPart {
        tag: "vera-secondary-targets-cold-launch-v1",
        under: 0xB484_C983,
        keys: &[
            "SecondaryTargets",
            "ColdLaunch",
            "ColdLaunchSpeed",
            "ColdLaunchFrames",
        ],
        fold: fold_secondary_targets_and_cold_launch,
    },
    DigestPart {
        tag: "vera-auto-scout-v1",
        under: 0xB557_4CB3,
        keys: &["AutoScout"],
        fold: fold_auto_scout,
    },
];

/// How many hits one radiation site may land on a building in one pass: the
/// `[Radiation]` limit and each type's own.
fn fold_radiation_building_damage_max_count(rules: &RuleSet, hasher: &mut PartHasher<'_>) {
    let global = rules.radiation.building_damage_max_count;
    let types: Vec<(&str, i32)> = rules
        .radiation
        .radiation_types
        .building_damage_max_counts()
        .collect();
    let unset = global == RadiationRules::default().building_damage_max_count && types.is_empty();
    if rules.phobos() && !unset {
        global.hash(hasher);
        types.hash(hasher);
    }
}

/// The dropship loadout's settings, units and carriers, and `[General]`'s
/// waits and delivery.
fn fold_dropship_loadout(rules: &RuleSet, hasher: &mut PartHasher<'_>) {
    rules.dropship_loadout.hash_into(rules.phobos(), hasher);
    let general = &rules.general;
    let phase = (
        general.dropship_wait_all,
        general.dropship_countdown,
        general.dropship_start_countdown,
        general.dropship_delivery,
    );
    let unset = (
        false,
        DROPSHIP_COUNTDOWN_DEFAULT,
        DROPSHIP_START_COUNTDOWN_DEFAULT,
        DropshipDeliveryMode::Default,
    );
    if phase != unset {
        phase.hash(hasher);
    }
}

/// VERA-only `SecondaryTargets=` masks and projectile cold-launch fields.
/// Defaults fold nothing, so stock rules keep their previous digest.
fn fold_secondary_targets_and_cold_launch(rules: &RuleSet, hasher: &mut PartHasher<'_>) {
    use crate::rules::projectile_type::{
        COLD_LAUNCH_FRAMES_DEFAULT, COLD_LAUNCH_SPEED_DEFAULT,
    };
    let targets: std::collections::BTreeMap<_, _> = rules
        .object_list
        .iter()
        .filter(|object| !object.secondary_targets.is_empty())
        .map(|object| {
            (
                (object.category, object.id.to_ascii_uppercase()),
                object.secondary_targets.bits(),
            )
        })
        .collect();
    let projectiles: std::collections::BTreeMap<String, (bool, i32, i32)> = rules
        .projectile_entries()
        .filter(|(_, projectile)| {
            projectile.cold_launch
                || projectile.cold_launch_speed != COLD_LAUNCH_SPEED_DEFAULT
                || projectile.cold_launch_frames != COLD_LAUNCH_FRAMES_DEFAULT
        })
        .map(|(id, projectile)| {
            (
                id.to_ascii_uppercase(),
                (
                    projectile.cold_launch,
                    projectile.cold_launch_speed,
                    projectile.cold_launch_frames,
                ),
            )
        })
        .collect();
    if !targets.is_empty() || !projectiles.is_empty() {
        (targets, projectiles).hash(hasher);
    }
}

/// VERA-only `AutoScout=` types. Folds nothing when no type sets it, so stock
/// rules keep their previous digest.
fn fold_auto_scout(rules: &RuleSet, hasher: &mut PartHasher<'_>) {
    let types: std::collections::BTreeSet<_> = rules
        .object_list
        .iter()
        .filter(|object| object.auto_scout)
        .map(|object| (object.category, object.id.to_ascii_uppercase()))
        .collect();
    if !types.is_empty() {
        types.hash(hasher);
    }
}

/// The hasher a [`DigestPart`] folds into. The part's tag goes in before its
/// first value, so a part that folds nothing leaves the digest as it was.
pub(in crate::rules) struct PartHasher<'a> {
    hasher: &'a mut StateHasher,
    tag: Option<&'static str>,
}

impl PartHasher<'_> {
    fn hasher(&mut self) -> &mut StateHasher {
        if let Some(tag) = self.tag.take() {
            tag.hash(&mut *self.hasher);
        }
        &mut *self.hasher
    }
}

impl Hasher for PartHasher<'_> {
    fn finish(&self) -> u64 {
        self.hasher.finish()
    }

    fn write(&mut self, bytes: &[u8]) {
        self.hasher().write(bytes);
    }

    fn write_u8(&mut self, value: u8) {
        self.hasher().write_u8(value);
    }

    fn write_u16(&mut self, value: u16) {
        self.hasher().write_u16(value);
    }

    fn write_u32(&mut self, value: u32) {
        self.hasher().write_u32(value);
    }

    fn write_u64(&mut self, value: u64) {
        self.hasher().write_u64(value);
    }

    fn write_u128(&mut self, value: u128) {
        self.hasher().write_u128(value);
    }

    fn write_usize(&mut self, value: usize) {
        self.hasher().write_usize(value);
    }

    fn write_i8(&mut self, value: i8) {
        self.hasher().write_i8(value);
    }

    fn write_i16(&mut self, value: i16) {
        self.hasher().write_i16(value);
    }

    fn write_i32(&mut self, value: i32) {
        self.hasher().write_i32(value);
    }

    fn write_i64(&mut self, value: i64) {
        self.hasher().write_i64(value);
    }

    fn write_i128(&mut self, value: i128) {
        self.hasher().write_i128(value);
    }

    fn write_isize(&mut self, value: isize) {
        self.hasher().write_isize(value);
    }
}

impl RuleSet {
    /// The digest of the inline parts, then of `parts` in order.
    pub(super) fn digest_with(&self, parts: &[DigestPart]) -> u64 {
        let mut hasher = self.config_hash_parts();
        for part in parts {
            (part.fold)(
                self,
                &mut PartHasher {
                    hasher: &mut hasher,
                    tag: Some(part.tag),
                },
            );
        }
        hasher.finish()
    }

    /// Whether `saved`, the digest of a player save written in `layout`, is
    /// these rules' digest without some of the newest [`LATER_PARTS`]: the
    /// parts added while `layout` was the newest save layout, which a save of
    /// that layout may predate. Saves of an older layout are converted, so
    /// they never come here. The caller compares the whole digest first.
    pub fn matches_save_without_newest_parts(&self, layout: u32, saved: u64) -> bool {
        self.matches_without_newest(LATER_PARTS, layout, saved)
    }

    fn matches_without_newest(&self, parts: &[DigestPart], layout: u32, saved: u64) -> bool {
        let newest = parts
            .iter()
            .rev()
            .take_while(|part| part.under == layout)
            .count();
        (parts.len() - newest..parts.len()).any(|kept| self.digest_with(&parts[..kept]) == saved)
    }

    /// Test builds only: each later part's tag and the save layout it was
    /// added under, oldest first.
    #[cfg(any(test, feature = "test-support"))]
    pub fn later_digest_part_layouts() -> impl Iterator<Item = (&'static str, u32)> {
        LATER_PARTS.iter().map(|part| (part.tag, part.under))
    }
}

#[cfg(all(test, tests_rules_o_z))]
#[path = "later_parts_tests.rs"]
mod tests;
