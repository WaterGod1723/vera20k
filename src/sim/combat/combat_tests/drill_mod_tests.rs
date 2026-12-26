//! Headless smoke tests for the shipped DRILL Deep-Drill Mining Truck mod.
//!
//! The tests read the real files under `data/Mods/DRILL` with `include_str!`
//! and `ModDefinition::read`, layer the rules/art additions onto a minimal
//! synthetic stock stub (no retail game data), and verify parsing, all-house
//! prerequisites, the 80-bale harvester role, the Yuri refinery dock rules/art
//! unlock, autocannon selection/legality, damage commit, art parsing and a
//! real spawned unit.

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
use crate::rules::object_type::{ObjectCategory, PipScale};
use crate::rules::ruleset::RuleSet;
use crate::rules::terrain_rules::{LandType, SpeedCostProfile};
use crate::sim::combat::combat_weapon::{
    TargetFacts, TargetFlight, TechnoKind, attacker_facts, select_weapon_against, weapon_for_index,
    what_weapon_should_i_use,
};
use crate::sim::house_state::HouseState;
use crate::sim::miner::MinerKind;
use crate::sim::pathfinding::PathGrid;
use crate::sim::production::owns_prerequisites;
use crate::sim::world::{Simulation, install_fixture_path_grid};
use crate::util::ini_roots::IniRootConfig;

const MOD_TITLE: &str = "Deep-Drill Mining Truck";
const MOD_DATA: &str = include_str!("../../../../data/Mods/DRILL/drill-rules.ini");
const MOD_ART: &str = include_str!("../../../../data/Mods/DRILL/drill-art.ini");
const RUNTIME_FILES: &[&str] = &[
    "mod.ini",
    "rules.ini",
    "art.ini",
    "drill-rules.ini",
    "drill-art.ini",
    "strings.ini",
    "strings.zh-CN.ini",
    "DRILL.glb",
    "DRILL.mask.png",
    "DRILLICON.png",
];

/// Minimal synthetic stock rules: three war factories, three refineries with
/// Battle Labs, a heavy tank, a light aircraft, an infantryman and the stock
/// HARVWH warhead used by the autocannon. Nothing else from retail is needed.
const STOCK_STUB: &str = "\
[General]
FixtureOnly=1
PrerequisitePower=GAPOWR
PrerequisiteFactory=GAWEAP,NAWEAP,YAWEAP
PrerequisiteBarracks=GAPILE
PrerequisiteRadar=GAAIRC
PrerequisiteTech=GATECH,NATECH,YATECH
PrerequisiteProc=GAREFN,NAREFN,YAREFN

[Countries]
0=Americans

[BuildingTypes]
0=GAWEAP
1=GATECH
2=GAREFN
3=NAWEAP
4=NATECH
5=NAREFN
6=YAWEAP
7=YATECH
8=YAREFN

[InfantryTypes]
0=E1

[VehicleTypes]
0=HTNK

[AircraftTypes]
0=HORNET

[Warheads]
0=HARVWH

[GAWEAP]
Strength=1000
Armor=wood
Factory=UnitType

[GATECH]
Strength=1000
Armor=wood

[GAREFN]
Strength=1000
Armor=wood
Refinery=yes
DockUnload=yes

[NAWEAP]
Strength=1000
Armor=wood
Factory=UnitType

[NATECH]
Strength=1000
Armor=wood

[NAREFN]
Strength=1000
Armor=wood
Refinery=yes
DockUnload=yes

[YAWEAP]
Strength=1000
Armor=wood
Factory=UnitType

[YATECH]
Strength=1000
Armor=wood

[YAREFN]
Strength=1000
Armor=wood
Refinery=yes

[E1]
Strength=125
Armor=none
Speed=4
Size=1

[HTNK]
Strength=400
Armor=heavy
Speed=6

[HORNET]
Strength=200
Armor=light
Speed=14

[HARVWH]
Verses=100%,80%,70%,50%,20%,20%,20%,15%,10%,400%,100%
InfDeath=1
ProneDamage=50%
";

fn fixture_rules_with(stub: &str, ares_on: bool) -> RuleSet {
    let _ares = read_ares_way(ares_on);
    let mut ini = IniFile::from_str(stub);
    ini.merge(&IniFile::from_str(MOD_DATA));
    let art = IniFile::from_str(MOD_ART);
    RuleSet::from_ini_with_fixed_art_for_test(&ini, &art).expect("DRILL fixture rules parse")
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
    let unit = rules.object("DRILL").expect("DRILL");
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
    let mut entity = GameEntity::test_default(1, "DRILL", "Americans", 10, 10);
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
        &mut SimRng::new(57),
        None,
    );
}

fn clear_map_simulation() -> Simulation {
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
    sim
}

#[test]
fn drill_mod_smoke_listing() {
    // This test module compiles into the root crate and nested workspace
    // crates, so locate the shipped mod folder from an ancestor manifest dir.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .map(|base| base.join("data/Mods/DRILL"))
        .find(|candidate| candidate.join("mod.ini").is_file())
        .expect("data/Mods/DRILL/mod.ini exists in the repository");
    let definition = ModDefinition::read(&dir).expect("DRILL mod.ini is readable");
    assert_eq!(definition.name.as_deref(), Some(MOD_TITLE));
    assert_eq!(definition.version.as_deref(), Some("1.0"));
    assert_eq!(definition.author.as_deref(), Some("VERA20K contributors"));
    assert!(
        definition
            .about
            .as_deref()
            .is_some_and(|about| about.contains("80 bales")
                && about.contains("Battle Lab")
                && about.contains("Refinery")),
        "mod.ini has the 80-bale Battle Lab/Refinery About line"
    );
    assert_eq!(definition.title("DRILL"), "Deep-Drill Mining Truck 1.0");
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
    assert!(rules_root.contains("2=drill-rules.ini"));
    let art_root = std::fs::read_to_string(dir.join("art.ini")).expect("art.ini readable");
    assert!(art_root.contains("1=artmd.ini"));
    assert!(art_root.contains("2=drill-art.ini"));
    // The standalone mod is independent of the other unit mod folders.
    for name in RUNTIME_FILES {
        let text = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
        for other in ["T055", "ASMVEH", "RVAN", "MHELI", "HLIFT"] {
            assert!(!text.contains(other), "{name} must not reference {other}");
        }
    }
}

#[test]
fn drill_mod_smoke_rules_harvester_and_gun() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form(), "Ares fixture reads rules the Ares way");

    let unit = rules.object("DRILL").expect("DRILL is registered");
    assert_eq!(unit.category, ObjectCategory::Vehicle);
    assert_eq!(unit.strength, 1500);
    assert!(unit.armor.eq_ignore_ascii_case("heavy"));
    assert_eq!(unit.cost, 2000);
    assert_eq!(unit.soylent, 1000);
    assert_eq!(unit.points, 60);
    assert_eq!(unit.tech_level, 8);
    assert_eq!(unit.speed, 3);
    assert_eq!(unit.sight, 5);
    assert_eq!(unit.sensors_sight, 0);
    assert!(!unit.naval);
    assert!(!unit.underwater);
    assert!(unit.harvester, "Harvester=yes");
    assert!(unit.resource_gatherer, "ResourceGatherer=yes");
    assert_eq!(unit.storage, 80, "Storage=80 bales");
    assert!(unit.dock.iter().any(|dock| dock == "NAREFN"));
    assert!(unit.dock.iter().any(|dock| dock == "GAREFN"));
    assert!(unit.dock.iter().any(|dock| dock == "YAREFN"));
    assert_eq!(unit.pip_scale, PipScale::Tiberium);
    assert!(unit.has_turret, "Turret=yes");
    assert_eq!(unit.turret_count, 0, "stock single Primary/ElitePrimary ladder");
    assert!(unit.crusher);
    assert!(unit.trainable);
    assert!(unit.self_healing);
    assert_eq!(unit.threat_posed, 0);
    assert_eq!(unit.weight, 5.0);
    assert_eq!(unit.size, 4.0);
    assert_eq!(unit.locomotor, LocomotorKind::Drive);
    assert_eq!(unit.speed_type, SpeedType::Wheel);
    assert_eq!(unit.movement_zone, MovementZone::Crusher);
    assert!(unit.secondary_targets.is_empty(), "no SecondaryTargets extension");
    assert_eq!(unit.primary(), Some("DrillGun"));
    assert_eq!(unit.elite_primary(), Some("DrillGunE"));
    assert_eq!(unit.secondary(), None, "single defensive autocannon only");
    assert_eq!(
        unit.elite_weapon_list.get(1).and_then(|slot| slot.as_deref()),
        None,
        "no elite secondary slot"
    );
    assert_eq!(
        (
            unit.weapon_flh(0, false).forward,
            unit.weapon_flh(0, false).lateral,
            unit.weapon_flh(0, false).height
        ),
        (83, 0, 112),
        "PrimaryFireFLH is read from the ART section"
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
            "DRILL Owner includes {country}"
        );
    }

    // The mod unlocks dock unloading on the Yuri refinery so the truck can
    // unload for every house; stock data has no DockUnload on YAREFN and
    // YAREFN's 2x2 footprint needs the (2,1) pad instead of Ares' (3,1).
    let yarefn = rules.object("YAREFN").expect("YAREFN is registered");
    assert!(yarefn.refinery, "YAREFN stays a refinery");
    assert!(yarefn.dock_unload, "[YAREFN] DockUnload=yes override applies");
    assert_eq!(
        yarefn.building_type_ext().dock_unload_cell,
        [2, 1],
        "drill-art.ini [YAREFN] DockUnloadCell=2,1 applies under Ares"
    );

    let weapon = |id: &str| {
        rules
            .weapon(id)
            .unwrap_or_else(|| panic!("weapon {id} exists"))
    };
    let gun = weapon("DrillGun");
    assert_eq!(
        (gun.damage, gun.rof, gun.range_leptons, gun.burst),
        (40, 30, 6 * 256, 1)
    );
    assert_eq!(gun.projectile.as_deref(), Some("DrillRound"));
    assert_eq!(gun.warhead.as_deref(), Some("HARVWH"));
    let gun_e = weapon("DrillGunE");
    assert_eq!(
        (gun_e.damage, gun_e.rof, gun_e.range_leptons, gun_e.burst),
        (55, 25, 6 * 256, 1)
    );
    assert_eq!(gun_e.projectile.as_deref(), Some("DrillRound"));
    assert_eq!(gun_e.warhead.as_deref(), Some("HARVWH"));
    assert_eq!(
        weapon_for_index(unit, 200, 0).and_then(|record| record.weapon_id),
        Some("DrillGunE"),
        "elite veterancy resolves the elite autocannon"
    );
    assert_eq!(
        weapon_for_index(unit, 200, 1).and_then(|record| record.weapon_id),
        None,
        "the second fixed slot names no weapon"
    );

    let projectile = rules
        .weapon_projectile(gun)
        .expect("DrillRound resolves");
    assert_eq!(projectile.id, "DrillRound");
    assert!(!projectile.aa, "AA=no: cannot engage aircraft");
    assert!(projectile.ag, "AG=yes: engages ground and surface targets");
    assert!(projectile.inviso, "Inviso=yes");
    assert_eq!(projectile.image.as_deref(), Some("none"));
    assert_eq!(projectile.rot, 0);
    assert!(!projectile.proximity);
    assert!(!projectile.shadow);
    assert!(projectile.subject_to_cliffs);
    assert!(projectile.subject_to_elevation);
    assert!(projectile.subject_to_walls);

    let warhead = rules.weapon_warhead(gun).expect("HARVWH resolves");
    assert_eq!(warhead.id, "HARVWH", "autocannon uses the stock ore-truck warhead");
    let multipliers: Vec<f64> = (0..11)
        .map(|armor| {
            f64::from_bits(
                warhead
                    .interaction(ArmorId::from_index(armor))
                    .multiplier()
                    .bits(),
            )
        })
        .collect();
    for (armor, expected, label) in [
        (0, 1.00, "none"),
        (4, 0.20, "medium"),
        (5, 0.20, "heavy"),
        (9, 4.00, "harvester"),
    ] {
        assert!(
            (multipliers[armor] - expected).abs() < 1e-9,
            "HARVWH vs {label} should be {expected}, got {}",
            multipliers[armor]
        );
    }

    // Stock (Ares-off) read agrees on the vehicle and the dock override.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let stock_unit = stock.object("DRILL").expect("stock DRILL");
    assert_eq!(stock_unit.strength, 1500);
    assert_eq!(stock_unit.storage, 80);
    assert_eq!(stock_unit.speed, 3);
    assert!(stock_unit.harvester);
    assert!(stock_unit.has_turret);
    assert!(stock
        .object("YAREFN")
        .expect("stock YAREFN")
        .dock_unload);
    assert_eq!(
        stock
            .object("YAREFN")
            .expect("stock YAREFN")
            .building_type_ext()
            .dock_unload_cell,
        [3, 1],
        "without Ares the stock (3,1) pad default applies"
    );
}

#[test]
fn drill_mod_smoke_buildable_by_every_side() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form());
    let mut interner = test_interner();
    assert_buildable(&rules, &mut interner, &["GAWEAP", "GAREFN", "GATECH"], true);
    assert_buildable(&rules, &mut interner, &["NAWEAP", "NAREFN", "NATECH"], true);
    assert_buildable(&rules, &mut interner, &["YAWEAP", "YAREFN", "YATECH"], true);
    // Any refinery satisfies PROC once its side's War Factory and Battle Lab exist.
    assert_buildable(&rules, &mut interner, &["GAWEAP", "YAREFN", "GATECH"], true);
    assert_buildable(&rules, &mut interner, &["GAWEAP", "GATECH"], false);
    assert_buildable(&rules, &mut interner, &["GAWEAP", "GAREFN"], false);
    assert_buildable(&rules, &mut interner, &["NAWEAP", "NAREFN"], false);
    assert_buildable(&rules, &mut interner, &["GAWEAP", "NAREFN", "NATECH"], false);
    assert_buildable(&rules, &mut interner, &[], false);

    // With Ares off only stock Prerequisite= (Allied factory + refinery + lab) applies.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let mut stock_interner = test_interner();
    assert_buildable(&stock, &mut stock_interner, &["GAWEAP", "GAREFN", "GATECH"], true);
    assert_buildable(&stock, &mut stock_interner, &["GAWEAP", "NAREFN", "GATECH"], true);
    assert_buildable(&stock, &mut stock_interner, &["GAWEAP", "GATECH"], false);
    assert_buildable(&stock, &mut stock_interner, &["NAWEAP", "NAREFN", "NATECH"], false);
    assert_buildable(&stock, &mut stock_interner, &["YAWEAP", "YAREFN", "YATECH"], false);
}

#[test]
fn drill_mod_smoke_weapon_selection_and_legality() {
    let rules = fixture_rules(true);
    let attacker = attacker_entity();
    let unit = rules.object("DRILL").expect("DRILL");
    let htnk = rules.object("HTNK").expect("HTNK");
    let gatech = rules.object("GATECH").expect("GATECH");
    let e1 = rules.object("E1").expect("E1");
    let hornet = rules.object("HORNET").expect("HORNET");

    // With no secondary slot, stock selection always returns slot 0.
    let tank = target_facts(htnk, TechnoKind::Unit, false, LandType::Clear);
    let building = target_facts(gatech, TechnoKind::Building, false, LandType::Clear);
    let infantry = target_facts(e1, TechnoKind::Infantry, false, LandType::Clear);
    let aircraft = target_facts(hornet, TechnoKind::Aircraft, true, LandType::Clear);
    for facts in [&tank, &building, &infantry, &aircraft] {
        assert_eq!(
            select_slot(&rules, &attacker, unit, facts),
            0,
            "DRILL has only the primary autocannon slot"
        );
    }

    // Live selector against real entities agrees; fire legality then refuses
    // the high-flying aircraft because DrillRound is AA=no.
    let terrain = test_grid(24, 24, |rx, ry| ResolvedTerrainCell {
        land_type: LandType::Clear.as_index(),
        ..test_clear_cell(rx, ry)
    });
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let drill_type = interner.intern("DRILL");
    let htnk_type = interner.intern("HTNK");
    let gatech_type = interner.intern("GATECH");
    let hornet_type = interner.intern("HORNET");

    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "DRILL", 10, 10, 1500, american_id, drill_type),
    );
    let tank_id = insert_live(
        &mut entities,
        marked_entity(2, "HTNK", 11, 10, 400, soviet_id, htnk_type),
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
        (
            index,
            weapon.weapon_id,
            weapon.warhead.id.clone(),
            weapon.weapon.damage,
        )
    };
    assert_eq!(
        select_live(tank_id),
        (0, "DrillGun", "HARVWH".to_string(), 40)
    );
    assert_eq!(
        select_live(building_id),
        (0, "DrillGun", "HARVWH".to_string(), 40)
    );
    assert_eq!(
        select_live(aircraft_id),
        (0, "DrillGun", "HARVWH".to_string(), 40),
        "selector reports the only slot; fire legality below refuses the aircraft"
    );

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
            obj: rules.object("DRILL").expect("DRILL"),
            target: Some(TargetKind::Entity(target_id)),
            weapon_index,
        }
        .fire_error(false)
    };
    assert_eq!(
        fire_error(aircraft_id, 0),
        crate::sim::combat::fire_error::FireError::Illegal,
        "AA=no autocannon refuses a high-flying aircraft"
    );
    for ground_id in [tank_id, building_id] {
        assert_ne!(
            fire_error(ground_id, 0),
            crate::sim::combat::fire_error::FireError::Illegal,
            "AG=yes autocannon admits ground target {ground_id}"
        );
    }
}

#[test]
fn drill_mod_smoke_damage_path() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form());
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let drill_type = interner.intern("DRILL");
    let e1_type = interner.intern("E1");
    let htnk_type = interner.intern("HTNK");
    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "DRILL", 10, 10, 1500, american_id, drill_type),
    );
    let infantry_id = insert_live(
        &mut entities,
        marked_entity(2, "E1", 11, 10, 125, soviet_id, e1_type),
    );
    let tank_id = insert_live(
        &mut entities,
        marked_entity(3, "HTNK", 11, 11, 400, soviet_id, htnk_type),
    );

    // Autocannon vs unarmoured infantry: 40 damage x 100% = 40.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        infantry_id,
        11,
        10,
        "DrillGun",
    );
    let after_gun = entities.health(infantry_id).unwrap().current();
    assert_eq!(after_gun, 85, "40 damage removes 40 HP from unarmoured E1");

    // Elite autocannon: 55 damage x 100% = 55.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        infantry_id,
        11,
        10,
        "DrillGunE",
    );
    let after_elite = entities.health(infantry_id).unwrap().current();
    assert_eq!(after_elite, 30, "55 damage removes 55 HP from unarmoured E1");

    // HARVWH does 20% to heavy armour: 40 x 20% = 8 and 55 x 20% = 11,
    // keeping the autocannon a weak defensive gun against tanks.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        tank_id,
        11,
        11,
        "DrillGun",
    );
    let after_tank = entities.health(tank_id).unwrap().current();
    let gun_damage = 400 - after_tank;
    assert!(
        (7..=8).contains(&gun_damage),
        "40 x 20% vs heavy should remove 7-8 HP, removed {gun_damage}"
    );
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        tank_id,
        11,
        11,
        "DrillGunE",
    );
    let after_tank_elite = entities.health(tank_id).unwrap().current();
    let elite_damage = after_tank - after_tank_elite;
    assert!(
        (10..=11).contains(&elite_damage),
        "55 x 20% vs heavy should remove 10-11 HP, removed {elite_damage}"
    );
}

#[test]
fn drill_mod_smoke_spawn_harvester_and_art() {
    let art_ini = IniFile::from_str(MOD_ART);
    let art = ArtRegistry::from_ini(&art_ini);
    let entry = art.get("DRILL").expect("[DRILL] art section parses");
    assert!(entry.voxel, "Voxel=yes");
    let model = entry.model.as_ref().expect("Model= and ModelSize= parse");
    assert_eq!(model.file, "DRILL.glb");
    assert_eq!(model.size, 300, "ModelSize=300");
    assert_eq!(model.voxels, None);
    assert_eq!(entry.turret_offset, [97, 0, 0], "TurretOffset=97");
    assert_eq!(entry.effective_turret_offset(false), [97, 0, 0]);
    assert_eq!(entry.cameo_picture.as_deref(), Some("DRILLICON.png"));

    let rules = fixture_rules(true);
    assert!(rules.object("DRILL").is_some());

    // Spawn a real DRILL on a clear fixture map: Harvester=yes must install
    // the 80-bale War chassis hold alongside its 1500 HP heavy hull.
    let mut sim = clear_map_simulation();
    let id = sim
        .spawn_object("DRILL", "Americans", 10, 10, 0, &rules)
        .expect("DRILL spawns");
    let entity = sim.substrate.entities.get(id).expect("DRILL entity");
    assert_eq!(entity.type_ref(), sim.interner.intern("DRILL"));
    assert_eq!(
        sim.substrate
            .entities
            .health(id)
            .expect("spawned DRILL has health")
            .current(),
        1500,
        "spawned DRILL is live at full strength"
    );
    let miner = sim.miner(id).expect("DRILL spawns with harvester state");
    assert_eq!(miner.kind(), MinerKind::War, "non-teleporting harvester chassis");
    assert_eq!(miner.capacity_bales(), 80, "Storage=80 becomes the bale capacity");
    assert!(miner.cargo().is_empty());
    assert!(!miner.is_full());
    assert!(entity.is_harvester(Some(miner)));
}
