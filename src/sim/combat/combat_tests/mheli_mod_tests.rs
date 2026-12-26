//! Headless smoke tests for the shipped MHELI Missile Helicopter mod data.
//!
//! The tests read the real files under `data/Mods/MHELI` with `include_str!`
//! and `ModDefinition::read`, layer the rules/art additions onto a minimal
//! synthetic stock stub (no retail game data), and drive production parsing,
//! prerequisite checking, weapon selection/fire legality, damage commit and
//! real Jumpjet unit spawning.

use std::path::Path;

use super::*;
use crate::assets::mod_definition::ModDefinition;
use crate::map::entities::EntityCategory;
use crate::map::resolved_terrain::{ResolvedTerrainCell, test_clear_cell, test_grid};
use crate::rules::ares_switch::read_ares_way;
use crate::rules::armor::ArmorId;
use crate::rules::art_data::ArtRegistry;
use crate::rules::ini_parser::IniFile;
use crate::rules::locomotor_type::{LocomotorKind, MovementZone, SpeedType};
use crate::rules::object_type::{ObjectCategory, ObjectType};
use crate::rules::ruleset::RuleSet;
use crate::rules::terrain_rules::{LandType, SpeedCostProfile};
use crate::sim::combat::combat_weapon::{
    TargetFacts, TargetFlight, TechnoKind, attacker_facts, select_weapon_against, weapon_for_index,
    what_weapon_should_i_use,
};
use crate::sim::house_state::HouseState;
use crate::sim::pathfinding::PathGrid;
use crate::sim::production::owns_prerequisites;
use crate::sim::world::{Simulation, install_fixture_path_grid};
use crate::util::fixed_math::SimFixed;
use crate::util::ini_roots::IniRootConfig;

const MOD_TITLE: &str = "Missile Helicopter";
const MOD_DATA: &str = include_str!("../../../../data/Mods/MHELI/mheli-rules.ini");
const MOD_ART: &str = include_str!("../../../../data/Mods/MHELI/mheli-art.ini");
const RUNTIME_FILES: &[&str] = &[
    "mod.ini",
    "rules.ini",
    "art.ini",
    "mheli-rules.ini",
    "mheli-art.ini",
    "strings.ini",
    "strings.zh-CN.ini",
    "MHELI.glb",
    "MHELI.mask.png",
    "MHELIICON.png",
    "MHeliMissile.glb",
    "MHeliMissile.mask.png",
];

/// Minimal synthetic stock rules: the six prerequisite buildings, a heavy
/// tank, a light-armour aircraft, an infantryman, the stock SAM warhead and
/// the stock pure anti-air projectile image name. Nothing else from retail
/// data is needed to parse the additions.
const STOCK_STUB: &str = "\
[General]\n\
PrerequisitePower=GAPOWR\n\
PrerequisiteFactory=GAWEAP,NAWEAP,YAWEAP\n\
PrerequisiteBarracks=GAPILE\n\
PrerequisiteRadar=GAAIRC\n\
PrerequisiteTech=GATECH,NATECH,YATECH\n\
PrerequisiteProc=GAREFN\n\
\n\
[BuildingTypes]\n\
0=GAWEAP\n1=GATECH\n2=NAWEAP\n3=NATECH\n4=YAWEAP\n5=YATECH\n\
\n\
[InfantryTypes]\n\
0=E1\n\
\n\
[VehicleTypes]\n\
0=HTNK\n\
\n\
[AircraftTypes]\n\
0=HORNET\n\
\n\
[Warheads]\n\
0=SA\n1=SAMWH\n\
[Animations]\n\
0=GUNFIRE\n1=DURASMOKE\n\
\n\
[GAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[GATECH]\nStrength=1000\nArmor=wood\n\
[NAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[NATECH]\nStrength=1000\nArmor=wood\n\
[YAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[YATECH]\nStrength=1000\nArmor=wood\n\
[HTNK]\nStrength=300\nArmor=heavy\nSpeed=6\n\
[E1]\nStrength=125\nArmor=none\nSpeed=4\n\
[HORNET]\nStrength=200\nArmor=light\nSpeed=14\n\
[SA]\nVerses=100%,100%,100%,90%,70%,25%,100%,25%,25%,0%,0%\n\
[SAMWH]\nCellSpread=.3\nPercentAtMax=1\nVerses=100%,100%,100%,100%,100%,100%,0%,0%,0%,100%,100%\n";

const STOCK_ART_STUB: &str = "[GUNFIRE]\nRate=450\n[DURASMOKE]\nRate=450\n";

/// Parse the shipped rules additions on `stub` with the fixed art additions.
fn fixture_rules_with(stub: &str, ares_on: bool) -> RuleSet {
    let _ares = read_ares_way(ares_on);
    let mut ini = IniFile::from_str(stub);
    ini.merge(&IniFile::from_str(MOD_DATA));
    let mut art = IniFile::from_str(STOCK_ART_STUB);
    art.merge(&IniFile::from_str(MOD_ART));
    RuleSet::from_ini_with_fixed_art_for_test(&ini, &art).expect("MHELI fixture rules parse")
}

fn fixture_rules(ares_on: bool) -> RuleSet {
    fixture_rules_with(STOCK_STUB, ares_on)
}

fn assert_buildable(
    rules: &RuleSet,
    interner: &mut StringInterner,
    buildings: &[&str],
    expected: bool,
) {
    let unit = rules.object("MHELI").expect("MHELI");
    let entities = EntityStore::default();
    let owner = interner.intern("H0");
    let mut house = HouseState::new(owner, 0, None, false, 0, 10);
    for name in buildings {
        let id = interner.intern(name);
        house
            .tracking_mut_for_test()
            .set_active_for_test(EntityCategory::Structure, id, 1);
    }
    assert_eq!(
        owns_prerequisites(&entities, interner, rules, &house, unit),
        expected,
        "prerequisites {buildings:?} with ares={}",
        rules.ares_form()
    );
}

fn attacker_entity() -> GameEntity {
    let mut entity = GameEntity::test_default(1, "MHELI", "Americans", 10, 10);
    entity.set_category_for_test(EntityCategory::Unit);
    entity
}

fn select_slot(
    rules: &RuleSet,
    attacker: &GameEntity,
    attacker_obj: &ObjectType,
    target: &TargetFacts<'_>,
) -> i32 {
    let facts = attacker_facts(
        attacker,
        crate::sim::mission::MissionCom::default(),
        attacker_obj,
    );
    what_weapon_should_i_use(rules, attacker_obj, &facts, Some(target), |index| {
        weapon_for_index(attacker_obj, 0, index).and_then(|record| record.weapon(rules))
    })
}

fn target_facts<'a>(
    obj: &'a ObjectType,
    kind: TechnoKind,
    high_flying: bool,
    land_type: LandType,
) -> TargetFacts<'a> {
    TargetFacts::Techno {
        obj,
        kind,
        flight: TargetFlight::Supplied {
            high: high_flying,
        },
        on_bridge: false,
        cell_land_type: land_type.as_index(),
        submerged: false,
        is_ally: false,
        webbable: false,
    }
}

fn detonate_weapon(
    rules: &RuleSet,
    entities: &mut EntityStore,
    interner: &mut StringInterner,
    source_id: u64,
    target_id: u64,
    rx: u16,
    ry: u16,
    weapon_id: &str,
) {
    let weapon = rules.weapon(weapon_id).expect("weapon exists");
    let warhead = rules.weapon_warhead(weapon).expect("warhead exists");
    let warhead_ref = interner.intern(&warhead.id);
    let weapon_ref = interner.intern(weapon_id);
    let detonation = ProjectileDetonation {
        projectile_id: 1,
        source_id,
        target: ProjectileTarget::Entity(target_id),
        impact: ProjectileCoord::new(i32::from(rx) * 256 + 128, i32::from(ry) * 256 + 128, 0),
        payload: payload_from_weapon(weapon.damage, warhead_ref, weapon_ref, rules, interner),
        reason: ProjectileDetonationReason::ReachedTarget,
    };
    emit_detonations(
        &[detonation],
        entities,
        rules,
        interner,
        false,
        &mut SimRng::new(55),
        None,
    );
}

#[test]
fn mheli_mod_smoke_listing() {
    // This test module is compiled both into the root crate and into nested
    // workspace crates (whose CARGO_MANIFEST_DIR is not the repository root),
    // so locate the shipped mod folder from the nearest ancestor that has it.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .map(|base| base.join("data/Mods/MHELI"))
        .find(|candidate| candidate.join("mod.ini").is_file())
        .expect("data/Mods/MHELI/mod.ini exists in the repository");
    let definition = ModDefinition::read(&dir).expect("MHELI mod.ini is readable");
    assert_eq!(definition.name.as_deref(), Some(MOD_TITLE));
    assert_eq!(definition.version.as_deref(), Some("1.0"));
    assert_eq!(definition.author.as_deref(), Some("VERA20K contributors"));
    assert!(
        definition
            .about
            .as_deref()
            .is_some_and(|about| about.contains("Battle Lab")),
        "mod.ini has the Battle Lab About line"
    );
    assert_eq!(definition.title("MHELI"), "Missile Helicopter 1.0");
    assert!(definition.declares_loading());
    let resources = definition.resources(&IniRootConfig::default());
    assert_eq!(resources.ini.rules.as_deref(), Some("rules.ini"));
    assert_eq!(resources.ini.art.as_deref(), Some("art.ini"));
    assert!(resources.requires_ares);
    assert!(!resources.requires_kratos);
    assert!(!resources.requires_phobos);

    for name in RUNTIME_FILES {
        let path = dir.join(name);
        assert!(path.is_file(), "runtime file {name} exists");
        assert!(
            std::fs::metadata(&path).is_ok_and(|meta| meta.len() > 0),
            "runtime file {name} is non-empty"
        );
    }
    let rules_root = std::fs::read_to_string(dir.join("rules.ini")).expect("rules.ini readable");
    assert!(rules_root.contains("1=rulesmd.ini"));
    assert!(rules_root.contains("2=mheli-rules.ini"));
    let art_root = std::fs::read_to_string(dir.join("art.ini")).expect("art.ini readable");
    assert!(art_root.contains("1=artmd.ini"));
    assert!(art_root.contains("2=mheli-art.ini"));
    // The standalone mod is independent of the Type055/ASMVEH/RVAN folders.
    for name in RUNTIME_FILES {
        let text = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
        for other in ["T055", "ASMVEH", "RVAN"] {
            assert!(
                !text.contains(other),
                "{name} must not reference {other}"
            );
        }
    }
}

#[test]
fn mheli_mod_smoke_rules_and_weapons() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form(), "Ares fixture reads rules the Ares way");

    let unit = rules.object("MHELI").expect("MHELI is registered");
    assert_eq!(unit.category, ObjectCategory::Vehicle);
    assert_eq!(unit.strength, 220);
    assert!(unit.armor.eq_ignore_ascii_case("light"));
    assert_eq!(unit.cost, 1250);
    assert_eq!(unit.soylent, 625);
    assert_eq!(unit.points, 30);
    assert_eq!(unit.tech_level, 8);
    assert_eq!(unit.speed, 13);
    assert_eq!(unit.sight, 8);
    assert_eq!(unit.sensors_sight, 0);
    assert!(!unit.naval);
    assert!(!unit.underwater);
    assert!(!unit.has_turret, "Turret=no");
    assert_eq!(unit.turret_count, 0);
    assert!(!unit.crusher);
    assert!(unit.trainable);
    assert_eq!(unit.threat_posed, 25);
    assert!(unit.jumpjet, "JumpJet=yes");
    assert!(unit.considered_aircraft, "ConsideredAircraft=yes");
    assert!(unit.hover_attack, "HoverAttack=yes");
    assert!(unit.crashable, "Crashable=yes");
    assert!(!unit.landable, "stays airborne; not a transport");
    assert!(!unit.balloon_hover);
    assert_eq!(unit.locomotor, LocomotorKind::Jumpjet);
    assert_eq!(unit.speed_type, SpeedType::Hover);
    assert_eq!(unit.movement_zone, MovementZone::Fly);
    // Canonical lowercase jumpjet keys apply; turn rate/accel keep the stock
    // constructor seed because no inert capital-J copy is shipped.
    assert_eq!(unit.jumpjet_params.turn_rate, 4);
    assert_eq!(unit.jumpjet_params.speed, SimFixed::from_num(34));
    assert_eq!(unit.jumpjet_params.climb, 14.0);
    assert_eq!(unit.jumpjet_params.crash, 40.0);
    assert_eq!(unit.jumpjet_params.height, 500);
    assert_eq!(unit.jumpjet_params.accel, 2.0);
    assert_eq!(unit.jumpjet_params.wobbles, 0.01);
    assert_eq!(unit.jumpjet_params.deviation, 1);
    assert!(!unit.jumpjet_params.no_wobbles);
    assert!(unit.secondary_targets.is_empty(), "no SecondaryTargets key");
    assert_eq!(unit.walk_rate, 1, "WalkRate=1 advances the body clip while moving");
    assert_eq!(unit.idle_rate, 1, "IdleRate=1 advances the body clip while hovering");
    assert_eq!(
        unit.burst_delays,
        [30, -1, -1, -1],
        "BurstDelay0=30 spaces the two ATGM shots across the pylons"
    );

    assert_eq!(unit.primary(), Some("MHeliATGM"));
    assert_eq!(unit.secondary(), Some("MHeliAAMissile"));
    assert_eq!(unit.elite_primary(), Some("MHeliATGME"));
    assert_eq!(
        unit.elite_weapon_list.get(1).and_then(|slot| slot.as_deref()),
        Some("MHeliAAMissileE")
    );
    assert_eq!(
        (unit.weapon_flh(0, false).forward, unit.weapon_flh(0, false).lateral, unit.weapon_flh(0, false).height),
        (63, 94, 55),
        "PrimaryFireFLH is read from the ART section"
    );
    assert_eq!(
        (unit.weapon_flh(1, false).forward, unit.weapon_flh(1, false).lateral, unit.weapon_flh(1, false).height),
        (67, 109, 76),
        "SecondaryFireFLH is read from the ART section"
    );
    for country in [
        "British",
        "French",
        "Germans",
        "Americans",
        "Alliance",
        "Russians",
        "Confederation",
        "Africans",
        "Arabs",
        "YuriCountry",
    ] {
        assert!(
            unit.owner
                .iter()
                .any(|owner| owner.eq_ignore_ascii_case(country)),
            "MHELI Owner includes {country}"
        );
    }

    let weapon = |id: &str| {
        rules
            .weapon(id)
            .unwrap_or_else(|| panic!("weapon {id} exists"))
    };
    let atgm = weapon("MHeliATGM");
    assert_eq!(
        (atgm.damage, atgm.rof, atgm.range_leptons, atgm.burst),
        (200, 150, 9 * 256, 2)
    );
    assert_eq!(atgm.projectile.as_deref(), Some("MHeliATGMProj"));
    assert_eq!(atgm.warhead.as_deref(), Some("MHeliATGW"));
    let atgm_e = weapon("MHeliATGME");
    assert_eq!(
        (atgm_e.damage, atgm_e.rof, atgm_e.range_leptons, atgm_e.burst),
        (250, 120, 9 * 256, 2)
    );
    assert_eq!(atgm_e.warhead.as_deref(), Some("MHeliATGW"));
    let aa = weapon("MHeliAAMissile");
    assert_eq!(
        (aa.damage, aa.rof, aa.range_leptons, aa.burst),
        (150, 120, 8 * 256, 1)
    );
    assert_eq!(aa.projectile.as_deref(), Some("MHeliSAM"));
    assert_eq!(aa.warhead.as_deref(), Some("SAMWH"));
    let aa_e = weapon("MHeliAAMissileE");
    assert_eq!(
        (aa_e.damage, aa_e.rof, aa_e.range_leptons, aa_e.burst),
        (200, 100, 8 * 256, 1)
    );
    assert_eq!(aa_e.warhead.as_deref(), Some("SAMWH"));
    for weapon in [atgm, atgm_e, aa, aa_e] {
        assert!(
            weapon.anim.iter().any(|anim| anim == "GUNFIRE"),
            "{} carries Anim=GUNFIRE for the muzzle blast",
            weapon.id
        );
    }

    // Elite veterancy resolves the elite records in both slots.
    let elite_primary = weapon_for_index(unit, 200, 0).expect("elite primary resolves");
    assert_eq!(elite_primary.weapon_id, Some("MHeliATGME"));
    let elite_secondary = weapon_for_index(unit, 200, 1).expect("elite secondary resolves");
    assert_eq!(elite_secondary.weapon_id, Some("MHeliAAMissileE"));

    let atgm_proj = rules
        .weapon_projectile(atgm)
        .expect("MHeliATGMProj resolves");
    assert_eq!(atgm_proj.id, "MHeliATGMProj");
    assert!(!atgm_proj.aa, "AA=no: cannot engage aircraft");
    assert!(atgm_proj.ag, "AG=yes: ground and surface targets");
    assert_eq!(atgm_proj.arm, 2);
    assert!(!atgm_proj.proximity);
    assert_eq!(atgm_proj.rot, 25, "ROT=25 gives visibly slow homing turns");
    assert!(atgm_proj.ranged);
    assert!(!atgm_proj.shadow);
    assert!(!atgm_proj.subject_to_cliffs);
    assert!(!atgm_proj.subject_to_elevation);
    assert!(!atgm_proj.subject_to_walls);
    assert_eq!(
        atgm_proj.image.as_deref(),
        Some("MHeliMissileArt"),
        "ATGM uses the original missile projectile art"
    );
    assert!(atgm_proj.voxel, "MHeliMissileArt makes the projectile a voxel model");
    assert!(atgm_proj.use_line_trail, "UseLineTrail=yes");
    assert_eq!(atgm_proj.line_trail_color, [255, 128, 32]);
    assert_eq!(atgm_proj.line_trail_color_decrement, 14);
    assert_eq!(
        atgm_proj.trailer.as_deref(),
        Some("DURASMOKE"),
        "Trailer= adds the stock smoke trail"
    );
    assert_eq!(atgm_proj.spawn_delay, 2, "SpawnDelay= sets nonzero trailer cadence");

    let sam = rules.weapon_projectile(aa).expect("MHeliSAM resolves");
    assert_eq!(sam.id, "MHeliSAM");
    assert!(sam.aa, "AA=yes: anti-aircraft missile");
    assert!(!sam.ag, "AG=no: refuses ground and surface targets");
    assert_eq!(sam.arm, 2);
    assert!(sam.proximity);
    assert_eq!(sam.rot, 45);
    assert!(sam.ranged);
    assert!(!sam.shadow);
    assert!(!sam.subject_to_cliffs);
    assert!(!sam.subject_to_elevation);
    assert!(!sam.subject_to_walls);
    assert_eq!(sam.image.as_deref(), Some("MHeliMissileArt"));
    assert!(sam.voxel);
    assert!(sam.use_line_trail);
    assert_eq!(sam.line_trail_color, [255, 128, 32]);
    assert_eq!(sam.line_trail_color_decrement, 14);
    assert_eq!(sam.trailer.as_deref(), Some("DURASMOKE"));
    assert_eq!(sam.spawn_delay, 2);
    assert_eq!(
        rules.weapon_warhead(aa).map(|warhead| warhead.id.as_str()),
        Some("SAMWH"),
        "secondary uses the stock pure anti-air warhead"
    );

    let wh = rules
        .weapon_warhead(atgm)
        .expect("MHeliATGW warhead resolves");
    assert_eq!(wh.id, "MHeliATGW");
    assert!(wh.wall);
    assert!(wh.wood);
    assert!((wh.cell_spread_f64 - 0.3).abs() < 1e-6, "CellSpread=.3");
    assert!(
        (wh.percent_at_max_f64 - 0.5).abs() < 1e-6,
        "PercentAtMax=.5"
    );
    let expected = [0.10, 0.20, 0.30, 0.70, 1.0, 1.10, 0.45, 0.40, 0.55, 1.0, 1.0];
    let multipliers = |warhead: &crate::rules::warhead_type::WarheadType| -> [f64; 11] {
        std::array::from_fn(|index| {
            f64::from_bits(
                warhead
                    .interaction(ArmorId::from_index(index))
                    .multiplier()
                    .bits(),
            )
        })
    };
    for (actual, want) in multipliers(wh).into_iter().zip(expected) {
        assert!(
            (actual - want).abs() < 1e-9,
            "MHeliATGW effective {actual} != {want}"
        );
    }
    let effective = multipliers(wh);
    assert!((effective[ArmorId::from_index(5).index()] - 1.10).abs() < 1e-9);
    assert!(effective[ArmorId::from_index(0).index()] <= 0.10, "weak vs none");
    assert!(
        effective[ArmorId::from_index(2).index()] <= 0.30,
        "weak vs plate"
    );

    // Stock (Ares-off) read agrees on the unit and jumpjet data.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let stock_unit = stock.object("MHELI").expect("stock MHELI");
    assert_eq!(stock_unit.strength, 220);
    assert_eq!(stock_unit.speed, 13);
    assert!(stock_unit.jumpjet);
    assert_eq!(stock_unit.jumpjet_params.speed, SimFixed::from_num(34));
    assert_eq!(stock_unit.jumpjet_params.height, 500);
}

#[test]
fn mheli_mod_smoke_buildable_by_every_side() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form());
    let mut interner = test_interner();
    assert_buildable(&rules, &mut interner, &["GAWEAP", "GATECH"], true);
    assert_buildable(&rules, &mut interner, &["NAWEAP", "NATECH"], true);
    assert_buildable(&rules, &mut interner, &["YAWEAP", "YATECH"], true);
    assert_buildable(&rules, &mut interner, &["GAWEAP"], false);
    assert_buildable(&rules, &mut interner, &["GATECH"], false);
    assert_buildable(&rules, &mut interner, &["GAWEAP", "NATECH"], false);
    assert_buildable(&rules, &mut interner, &[], false);

    // With Ares off only stock Prerequisite= (the Allied pair) applies.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let mut stock_interner = test_interner();
    assert_buildable(&stock, &mut stock_interner, &["GAWEAP", "GATECH"], true);
    assert_buildable(&stock, &mut stock_interner, &["NAWEAP", "NATECH"], false);
    assert_buildable(&stock, &mut stock_interner, &["YAWEAP", "YATECH"], false);
}

#[test]
fn mheli_mod_smoke_weapon_selection_and_legality() {
    let rules = fixture_rules(true);
    let attacker = attacker_entity();
    let unit = rules.object("MHELI").expect("MHELI");
    let htnk = rules.object("HTNK").expect("HTNK");
    let gatech = rules.object("GATECH").expect("GATECH");
    let e1 = rules.object("E1").expect("E1");
    let hornet = rules.object("HORNET").expect("HORNET");

    // Ground, building and infantry targets select the primary ATGM slot.
    let tank = target_facts(htnk, TechnoKind::Unit, false, LandType::Clear);
    let building = target_facts(gatech, TechnoKind::Building, false, LandType::Clear);
    let infantry = target_facts(e1, TechnoKind::Infantry, false, LandType::Clear);
    let aircraft = target_facts(hornet, TechnoKind::Aircraft, true, LandType::Clear);
    assert_eq!(select_slot(&rules, &attacker, unit, &tank), 0);
    assert_eq!(select_slot(&rules, &attacker, unit, &building), 0);
    assert_eq!(select_slot(&rules, &attacker, unit, &infantry), 0);
    // A high-flying target reaches arm V: secondary projectile AA=yes.
    assert_eq!(
        select_slot(&rules, &attacker, unit, &aircraft),
        1,
        "high-flying aircraft selects the AA secondary"
    );

    // Live selector against real entities agrees.
    let terrain = test_grid(24, 24, |rx, ry| ResolvedTerrainCell {
        land_type: LandType::Clear.as_index(),
        ..test_clear_cell(rx, ry)
    });
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let mheli_type = interner.intern("MHELI");
    let htnk_type = interner.intern("HTNK");
    let gatech_type = interner.intern("GATECH");
    let hornet_type = interner.intern("HORNET");

    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "MHELI", 10, 10, 220, american_id, mheli_type),
    );
    let tank_id = insert_live(
        &mut entities,
        marked_entity(2, "HTNK", 11, 10, 300, soviet_id, htnk_type),
    );
    let mut building_entity = marked_entity(3, "GATECH", 9, 10, 1000, soviet_id, gatech_type);
    building_entity.set_category_for_test(EntityCategory::Structure);
    building_entity.set_is_voxel_for_test(false);
    let building_id = insert_live(&mut entities, building_entity);
    let mut hornet_entity = marked_entity(4, "HORNET", 14, 10, 200, soviet_id, hornet_type);
    hornet_entity.set_category_for_test(EntityCategory::Aircraft);
    hornet_entity.set_is_voxel_for_test(false);
    let aircraft_id = insert_marked(&mut entities, hornet_entity);
    entities
        .get_mut(aircraft_id)
        .expect("aircraft live")
        .position
        .set_exact_z_leptons_for_test(Some(1500));

    // Face east at the aircraft so the facing gate does not mask legality.
    let attacker_pos = entities.get(attacker_id).expect("attacker live").position;
    let aircraft_pos = entities.get(aircraft_id).expect("aircraft live").position;
    let facing = crate::sim::movement::turret::facing_toward_lepton(
        attacker_pos.rx(),
        attacker_pos.ry(),
        attacker_pos.sub_x(),
        attacker_pos.sub_y(),
        aircraft_pos.rx(),
        aircraft_pos.ry(),
        aircraft_pos.sub_x(),
        aircraft_pos.sub_y(),
    );
    *entities
        .body_facing_mut_for_test(attacker_id)
        .expect("body facing") = crate::sim::movement::FacingClass::new(facing, 0);

    let sim = Simulation::new();
    let live_attacker = entities.get(attacker_id).expect("attacker live").clone();
    let facts = attacker_facts(
        &live_attacker,
        crate::sim::mission::MissionCom::default(),
        unit,
    );
    let select_live = |target_id: u64| {
        let target = TargetKind::Entity(target_id);
        let (index, selected) = select_weapon_against(
            &rules,
            &live_attacker,
            unit,
            &facts,
            Some(&target),
            &entities,
            &sim.terrain_objects,
            None,
            0,
            &interner,
            Some(&terrain),
            None,
        )
        .expect("target resolves");
        let weapon = selected.expect("selected weapon resolves");
        (index, weapon.weapon_id, weapon.warhead.id.clone(), weapon.weapon.damage)
    };
    assert_eq!(select_live(tank_id), (0, "MHeliATGM", "MHeliATGW".to_string(), 200));
    assert_eq!(select_live(building_id), (0, "MHeliATGM", "MHeliATGW".to_string(), 200));
    assert_eq!(
        select_live(aircraft_id),
        (1, "MHeliAAMissile", "SAMWH".to_string(), 150)
    );

    // Fire legality: primary ATGM refuses the high-flying aircraft (AA=no);
    // secondary SAM admits it (AA=yes). The primary's AG=yes admits ground
    // targets; the secondary is only reached for high-flying targets by the
    // selector and its projectile is authored AA=yes, AG=no.
    let mut sim = Simulation::new();
    sim.interner = interner;
    sim.substrate.entities = entities;
    sim.map.resolved_terrain = Some(terrain);
    let fire_error = |target_id: u64, weapon_index: i32| {
        crate::sim::combat::fire_error_world::FireSubject {
            occupancy: &sim.substrate.occupancy,
            entities: &sim.substrate.entities,
            spawn_managers: &sim.substrate.spawn_managers,
            bombs: &sim.bombs,
            voxel_anims: &sim.substrate.voxel_anims,
            interner: &sim.interner,
            terrain_objects: &sim.terrain_objects,
            session: &sim.session,
            alliances: &sim.house_alliances,
            active_wave_links: &sim.active_wave_links,
            houses: &sim.houses,
            terrain: sim.map.resolved_terrain.as_ref(),
            overlays: sim.map.overlay_grid.as_ref(),
            power_states: &sim.power_states,
            rules: &rules,
            fog: None,
            firer: sim.substrate.entities.get(attacker_id).expect("attacker"),
            obj: rules.object("MHELI").expect("MHELI"),
            target: Some(TargetKind::Entity(target_id)),
            weapon_index,
        }
        .fire_error(false)
    };
    assert_eq!(
        fire_error(aircraft_id, 0),
        crate::sim::combat::fire_error::FireError::Illegal,
        "AA=no primary refuses a high-flying aircraft"
    );
    assert_ne!(
        fire_error(aircraft_id, 1),
        crate::sim::combat::fire_error::FireError::Illegal,
        "AA=yes secondary admits a high-flying aircraft"
    );
    for ground_id in [tank_id, building_id] {
        assert_ne!(
            fire_error(ground_id, 0),
            crate::sim::combat::fire_error::FireError::Illegal,
            "AG=yes primary admits ground target {ground_id}"
        );
    }
    assert!(
        !rules.weapon_projectile(rules.weapon("MHeliAAMissile").unwrap()).unwrap().ag,
        "the secondary projectile stays AG=no even though native T41 only gates non-techno targets"
    );
}

#[test]
fn mheli_mod_smoke_damage_path() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form());
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let mheli_type = interner.intern("MHELI");
    let htnk_type = interner.intern("HTNK");
    let hornet_type = interner.intern("HORNET");
    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "MHELI", 10, 10, 220, american_id, mheli_type),
    );
    let tank_id = insert_live(
        &mut entities,
        marked_entity(2, "HTNK", 11, 10, 300, soviet_id, htnk_type),
    );
    let elite_tank_id = insert_live(
        &mut entities,
        marked_entity(4, "HTNK", 30, 30, 300, soviet_id, htnk_type),
    );
    let mut hornet_entity = marked_entity(3, "HORNET", 14, 10, 200, soviet_id, hornet_type);
    hornet_entity.set_category_for_test(EntityCategory::Aircraft);
    hornet_entity.set_is_voxel_for_test(false);
    let aircraft_id = insert_live(&mut entities, hornet_entity);

    // One ATGM missile: 200 damage x ~110% vs heavy truncates to 219
    // (the native percent read keeps 110% one ULP below 1.1).
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        tank_id,
        11,
        10,
        "MHeliATGM",
    );
    let tank_after = entities.health(tank_id).unwrap().current();
    let atgm_damage = 300 - tank_after;
    assert_eq!(
        atgm_damage, 219,
        "200 x ~110% vs heavy truncates to 219 HP"
    );

    // Elite missile: 250 damage x ~110% vs heavy truncates to 274 HP.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        elite_tank_id,
        30,
        30,
        "MHeliATGME",
    );
    let tank_elite_after = entities.health(elite_tank_id).unwrap().current();
    let elite_damage = 300 - tank_elite_after;
    assert_eq!(
        elite_damage, 274,
        "250 x ~110% vs heavy truncates to 274 HP"
    );

    // AA missile: 150 damage x 100% vs light aircraft removes exactly 150 HP.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        aircraft_id,
        14,
        10,
        "MHeliAAMissile",
    );
    let aircraft_after = entities.health(aircraft_id).unwrap().current();
    assert_eq!(aircraft_after, 200 - 150, "AA missile removes 150 HP from a light aircraft");
    let _ = attacker_id;
}

#[test]
fn mheli_mod_smoke_spawn_and_art() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .map(|base| base.join("data/Mods/MHELI"))
        .find(|candidate| candidate.join("mod.ini").is_file())
        .expect("data/Mods/MHELI/mod.ini exists in the repository");
    let art_ini = IniFile::from_str(MOD_ART);
    let art = ArtRegistry::from_ini(&art_ini);
    let entry = art.get("MHELI").expect("[MHELI] art section parses");
    assert!(entry.voxel, "Voxel=yes");
    let model = entry.model.as_ref().expect("Model= and ModelSize= parse");
    assert_eq!(model.file, "MHELI.glb");
    assert_eq!(model.size, 520, "ModelSize=520");
    assert_eq!(model.voxels, None);
    assert_eq!(entry.turret_offset, [0, 0, 0], "no TurretOffset");
    assert_eq!(entry.effective_turret_offset(false), [0, 0, 0]);
    assert_eq!(entry.cameo_picture.as_deref(), Some("MHELIICON.png"));

    let missile = art
        .get("MHeliMissileArt")
        .expect("[MHeliMissileArt] art section parses");
    assert!(missile.voxel, "missile Voxel=yes");
    let missile_model = missile
        .model
        .as_ref()
        .expect("missile Model= and ModelSize= parse");
    assert_eq!(missile_model.file, "MHeliMissile.glb");
    assert_eq!(missile_model.size, 240, "missile ModelSize=240");
    assert_eq!(missile_model.voxels, None);

    // The helicopter GLB carries the body/shadow nodes, rotor child nodes and
    // one `body` clip that spins both rotors (keys name only, no retail data).
    let glb_path = dir.join("MHELI.glb");
    let glb = std::fs::read(&glb_path).expect("MHELI.glb readable");
    assert_eq!(&glb[0..4], b"glTF");
    let json_len = u32::from_le_bytes(glb[12..16].try_into().unwrap()) as usize;
    let gltf: serde_json::Value =
        serde_json::from_slice(&glb[20..20 + json_len]).expect("MHELI.glb JSON chunk parses");
    let node_names: Vec<&str> = gltf["nodes"]
        .as_array()
        .expect("nodes")
        .iter()
        .filter_map(|node| node["name"].as_str())
        .collect();
    for name in ["body", "shadow", "rotor_main", "rotor_tail"] {
        assert!(node_names.contains(&name), "MHELI.glb has node {name}");
    }
    let clips = gltf["animations"].as_array().expect("animations");
    assert_eq!(clips.len(), 1, "one body clip");
    assert_eq!(clips[0]["name"], "body");
    let targets: Vec<String> = clips[0]["channels"]
        .as_array()
        .expect("channels")
        .iter()
        .map(|channel| {
            let node = channel["target"]["node"].as_u64().expect("node index") as usize;
            format!(
                "{}:{}",
                node_names[node],
                channel["target"]["path"].as_str().unwrap_or("")
            )
        })
        .collect();
    assert!(targets.contains(&"rotor_main:rotation".to_string()));
    assert!(targets.contains(&"rotor_tail:rotation".to_string()));
    let missile_glb = std::fs::read(dir.join("MHeliMissile.glb")).expect("missile GLB readable");
    assert_eq!(&missile_glb[0..4], b"glTF");
    assert!(dir.join("MHeliMissile.mask.png").is_file());

    let rules = fixture_rules(true);
    assert!(rules.object("MHELI").is_some());

    // Spawn a real MHELI on a clear fixture map: JumpJet=yes with the stock
    // Jumpjet locomotor must instantiate a live unit without retail data.
    let mut sim = Simulation::new();
    let span = 40_i32;
    sim.set_playfield_bounds_for_test(Some(crate::map::playfield::PlayfieldBounds {
        base: 0,
        off_fc: -span,
        off_100: -span,
        off_104: span * 2,
        off_108: span * 2,
    }));
    let clear_costs = SpeedCostProfile {
        foot: Some(crate::util::native_x87::NativeF32Bits::ONE),
        track: Some(crate::util::native_x87::NativeF32Bits::ONE),
        wheel: Some(crate::util::native_x87::NativeF32Bits::ONE),
        float: Some(crate::util::native_x87::NativeF32Bits::POSITIVE_ZERO),
        amphibious: Some(crate::util::native_x87::NativeF32Bits::ONE),
        float_beach: Some(crate::util::native_x87::NativeF32Bits::ONE),
        hover: Some(crate::util::native_x87::NativeF32Bits::ONE),
        winged: Some(crate::util::native_x87::NativeF32Bits::ONE),
    };
    let terrain = test_grid(40, 40, |rx, ry| {
        let mut cell = crate::map::resolved_terrain::test_loader_clear_cell(rx, ry);
        cell.land_type = LandType::Clear.as_index();
        cell.base_land_type = LandType::Clear.as_index();
        cell.speed_costs = clear_costs;
        cell.base_speed_costs = clear_costs;
        cell
    });
    sim.install_resolved_terrain_for_new_map(terrain);
    let grid = PathGrid::test_all_passable(40, 40);
    install_fixture_path_grid(&mut sim.map.path_grid, Some(&grid));
    sim.set_playfield_size_height_for_test(Some(span));
    let terrain = sim.map.resolved_terrain.as_ref().expect("fixture terrain");
    sim.map.zone_grid = Some(
        crate::sim::pathfinding::zone_map::ZoneGrid::build_with_terrain(
            &grid, terrain, &[], 40, 40,
        )
        .into(),
    );
    let id = sim
        .spawn_object("MHELI", "Americans", 10, 10, 0, &rules)
        .expect("MHELI spawns");
    let entity = sim.substrate.entities.get(id).expect("MHELI entity");
    assert_eq!(entity.type_ref(), sim.interner.intern("MHELI"));
    assert_eq!(
        sim.substrate
            .entities
            .health(id)
            .expect("spawned MHELI has health")
            .current(),
        220,
        "spawned MHELI is live at full strength"
    );
}
