//! Headless smoke tests for the shipped ASMVEH Coastal Anti-Ship Missile
//! Vehicle mod data.
//!
//! The tests read the real files under `data/Mods/ASMVEH` with `include_str!`
//! and `ModDefinition::read`, layer the rules/art additions onto a minimal
//! synthetic stock stub (no retail game data), and drive production parsing,
//! prerequisite checking, weapon selection/fire legality, cold-launch flight
//! and damage commit code.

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
use crate::rules::terrain_rules::LandType;
use crate::sim::combat::combat_weapon::{
    TargetFacts, TargetFlight, TechnoKind, attacker_facts, select_weapon_against, weapon_for_index,
    what_weapon_should_i_use,
};
use crate::sim::house_state::HouseState;
use crate::sim::production::owns_prerequisites;
use crate::sim::world::Simulation;
use crate::util::ini_roots::IniRootConfig;

const MOD_TITLE: &str = "Coastal Anti-Ship Missile Vehicle";
const MOD_DATA: &str = include_str!("../../../../data/Mods/ASMVEH/asm-rules.ini");
const MOD_ART: &str = include_str!("../../../../data/Mods/ASMVEH/asm-art.ini");
const RUNTIME_FILES: &[&str] = &[
    "mod.ini",
    "rules.ini",
    "art.ini",
    "asm-rules.ini",
    "asm-art.ini",
    "strings.ini",
    "strings.zh-CN.ini",
    "ASMVEH.glb",
    "ASMVEH.mask.png",
    "ASMVEHICON.png",
    "ASMMissile.glb",
    "ASMMissile.mask.png",
];

/// Minimal synthetic stock rules: the six prerequisite buildings, a surface
/// ship, a heavy tank, a light-armour aircraft, an infantryman and a stock
/// warhead. Nothing else from retail data is needed to parse the additions.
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
0=DEST\n1=HTNK\n\
\n\
[AircraftTypes]\n\
0=HORNET\n\
\n\
[Animations]\n\
0=GUNFIRE\n1=DURASMOKE\n\
\n\
[Warheads]\n\
0=SA\n\
\n\
[GAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[GATECH]\nStrength=1000\nArmor=wood\n\
[NAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[NATECH]\nStrength=1000\nArmor=wood\n\
[YAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[YATECH]\nStrength=1000\nArmor=wood\n\
[DEST]\nStrength=600\nArmor=heavy\nSpeed=6\nNaval=yes\nSpeedType=Float\nMovementZone=Water\n\
[HTNK]\nStrength=300\nArmor=heavy\nSpeed=6\n\
[E1]\nStrength=600\nArmor=heavy\nSpeed=4\n\
[HORNET]\nStrength=200\nArmor=light\nSpeed=14\n\
[SA]\nVerses=100%,100%,100%,90%,70%,25%,100%,25%,25%,0%,0%\n";

/// Parse the shipped rules additions on `stub` with the fixed art additions.
fn fixture_rules_with(stub: &str, ares_on: bool) -> RuleSet {
    let _ares = read_ares_way(ares_on);
    let mut ini = IniFile::from_str(stub);
    ini.merge(&IniFile::from_str(MOD_DATA));
    let art = IniFile::from_str(MOD_ART);
    RuleSet::from_ini_with_fixed_art_for_test(&ini, &art).expect("ASMVEH fixture rules parse")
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
    let unit = rules.object("ASMVEH").expect("ASMVEH");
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
    let mut entity = GameEntity::test_default(1, "ASMVEH", "Americans", 10, 10);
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
    submerged: bool,
) -> TargetFacts<'a> {
    TargetFacts::Techno {
        obj,
        kind,
        flight: TargetFlight::Supplied { high: high_flying },
        on_bridge: false,
        cell_land_type: land_type.as_index(),
        submerged,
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
fn asmveh_mod_smoke_listing() {
    // This test module is compiled both into the root crate and into nested
    // workspace crates (whose CARGO_MANIFEST_DIR is not the repository root),
    // so locate the shipped mod folder from the nearest ancestor that has it.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .map(|base| base.join("data/Mods/ASMVEH"))
        .find(|candidate| candidate.join("mod.ini").is_file())
        .expect("data/Mods/ASMVEH/mod.ini exists in the repository");
    let definition = ModDefinition::read(&dir).expect("ASMVEH mod.ini is readable");
    assert_eq!(definition.name.as_deref(), Some(MOD_TITLE));
    assert_eq!(definition.version.as_deref(), Some("1.0"));
    assert_eq!(definition.author.as_deref(), Some("VERA20K contributors"));
    assert!(
        definition
            .about
            .as_deref()
            .is_some_and(|about| !about.is_empty()),
        "mod.ini has an About line"
    );
    assert_eq!(definition.title("ASMVEH"), "Coastal Anti-Ship Missile Vehicle 1.0");
    assert!(definition.declares_loading());
    let resources = definition.resources(&IniRootConfig::default());
    assert_eq!(resources.ini.rules.as_deref(), Some("rules.ini"));
    assert_eq!(resources.ini.art.as_deref(), Some("art.ini"));
    assert!(resources.requires_ares);
    assert!(!resources.requires_kratos);
    assert!(!resources.requires_phobos);

    // Every runtime file in the standalone mod folder is present and non-empty.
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
    assert!(rules_root.contains("2=asm-rules.ini"));
    let art_root = std::fs::read_to_string(dir.join("art.ini")).expect("art.ini readable");
    assert!(art_root.contains("1=artmd.ini"));
    assert!(art_root.contains("2=asm-art.ini"));
    // The standalone mod is independent of the Type055 mod folder.
    for name in RUNTIME_FILES {
        let text = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
        assert!(!text.contains("T055"), "{name} must not reference Type055");
    }
}

#[test]
fn asmveh_mod_smoke_rules() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form(), "Ares fixture reads rules the Ares way");

    let unit = rules.object("ASMVEH").expect("ASMVEH is registered");
    assert_eq!(unit.category, ObjectCategory::Vehicle);
    assert_eq!(unit.strength, 320);
    assert!(unit.armor.eq_ignore_ascii_case("light"));
    assert_eq!(unit.cost, 1400);
    assert_eq!(unit.soylent, 700);
    assert_eq!(unit.points, 40);
    assert_eq!(unit.tech_level, 8);
    assert_eq!(unit.speed, 6);
    assert_eq!(unit.sight, 8);
    assert_eq!(unit.sensors_sight, 0, "no SensorsSight: not an ASW unit");
    assert!(!unit.naval, "ASMVEH is land-only");
    assert!(!unit.underwater);
    assert!(!unit.has_turret, "Turret=no");
    assert_eq!(unit.turret_count, 0);
    assert_eq!(
        unit.burst_delays,
        [-1, -1, -1, -1],
        "BurstDelay0 must not be set on a Burst=1 weapon"
    );
    assert!(!unit.turret_spins);
    assert!(unit.crusher);
    assert_eq!(unit.threat_posed, 35);
    assert!(
        unit.secondary_targets.is_empty(),
        "no SecondaryTargets extension on the single-weapon truck"
    );
    assert_eq!(unit.locomotor, LocomotorKind::Drive);
    assert_eq!(unit.speed_type, SpeedType::Wheel);
    assert_eq!(unit.movement_zone, MovementZone::Normal);
    assert_eq!(unit.primary(), Some("ASMLauncher"));
    assert_eq!(unit.secondary(), None, "ASMVEH has no Secondary weapon");
    assert_eq!(unit.elite_primary(), Some("ASMLauncherE"));
    assert_eq!(
        unit.elite_weapon_list.get(1).and_then(|slot| slot.as_deref()),
        None,
        "ASMVEH has no EliteSecondary weapon"
    );
    let flh = unit.weapon_flh(0, false);
    assert_eq!((flh.forward, flh.lateral, flh.height), (35, 0, 165));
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
            "ASMVEH Owner includes {country}"
        );
    }

    let weapon = |id: &str| {
        rules
            .weapon(id)
            .unwrap_or_else(|| panic!("weapon {id} exists"))
    };
    let launcher = weapon("ASMLauncher");
    assert_eq!(
        (launcher.damage, launcher.rof, launcher.range_leptons, launcher.burst),
        (300, 180, 13 * 256, 1)
    );
    assert_eq!(launcher.projectile.as_deref(), Some("ASMMissile"));
    assert_eq!(launcher.warhead.as_deref(), Some("ASMWH"));
    assert_eq!(launcher.anim, ["GUNFIRE"], "launcher carries the stock muzzle flash");
    let launcher_elite = weapon("ASMLauncherE");
    assert_eq!(
        (launcher_elite.damage, launcher_elite.rof, launcher_elite.range_leptons),
        (400, 150, 13 * 256)
    );
    assert_eq!(launcher_elite.projectile.as_deref(), Some("ASMMissile"));
    assert_eq!(launcher_elite.warhead.as_deref(), Some("ASMWH"));
    assert_eq!(launcher_elite.anim, ["GUNFIRE"], "elite launcher carries the muzzle flash");
    // The elite slot resolves to ASMLauncherE at Elite veterancy.
    let elite_record = weapon_for_index(unit, 200, 0).expect("elite primary resolves");
    assert_eq!(elite_record.weapon_id, Some("ASMLauncherE"));
    assert_eq!(
        weapon_for_index(unit, 0, 1).and_then(|record| record.weapon_id),
        None,
        "slot 1 is empty"
    );

    let missile = rules
        .weapon_projectile(launcher)
        .expect("ASMLauncher projectile resolves");
    assert_eq!(missile.id, "ASMMissile");
    assert!(!missile.aa, "AA=no: cannot engage aircraft");
    assert!(missile.ag, "AG=yes: surface ships and land targets");
    assert_eq!(missile.arm, 2);
    assert!(!missile.proximity);
    assert_eq!(missile.rot, 20, "ROT=20 gives a slow V3-like turn");
    assert!(missile.cold_launch);
    assert_eq!(missile.cold_launch_speed, 32);
    assert_eq!(missile.cold_launch_frames, 36, "ColdLaunchFrames=36");
    assert_eq!(missile.course_lock_duration, 20, "CourseLockDuration=20");
    assert_eq!(missile.acceleration, 2, "Acceleration=2");
    assert!(missile.ranged);
    assert!(!missile.shadow);
    assert_eq!(missile.trailer.as_deref(), Some("DURASMOKE"));
    assert_eq!(missile.spawn_delay, 2, "SpawnDelay=2");
    assert!(!missile.subject_to_cliffs);
    assert!(!missile.subject_to_elevation);
    assert!(!missile.subject_to_walls);

    let wh = rules.weapon_warhead(launcher).expect("ASMLauncher warhead resolves");
    assert_eq!(wh.id, "ASMWH");
    assert!(wh.wall);
    assert!(wh.wood);
    assert_eq!(wh.cell_spread_f64, 1.0);
    assert_eq!(wh.percent_at_max_f64, 0.25);

    let expected = [0.05, 0.15, 0.30, 0.60, 0.85, 1.10, 0.85, 0.75, 0.65, 1.0, 1.0];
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
            "ASMWH effective {actual} != {want}"
        );
    }
    let effective = multipliers(wh);
    assert!(
        (effective[ArmorId::from_index(5).index()] - 1.10).abs() < 1e-9,
        "heavy armor multiplier is 110%"
    );
    assert!(effective[ArmorId::from_index(0).index()] <= 0.05, "weak vs none");
    assert!(effective[ArmorId::from_index(1).index()] <= 0.15, "weak vs flak");
    assert!(effective[ArmorId::from_index(2).index()] <= 0.30, "weak vs plate");

    // Stock (Ares-off) read fills the original Verses table byte-for-byte.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let stock_wh = stock.warhead("ASMWH").expect("stock ASMWH");
    for (actual, want) in stock_wh.verses_f64.into_iter().zip(expected) {
        assert!(
            (actual - want).abs() < 1e-9,
            "stock ASMWH {actual} != {want}"
        );
    }
}

#[test]
fn asmveh_mod_smoke_buildable_by_every_side() {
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
fn asmveh_mod_smoke_weapon_selection_and_air_legality() {
    let rules = fixture_rules(true);
    let attacker = attacker_entity();
    let unit = rules.object("ASMVEH").expect("ASMVEH");
    let dest = rules.object("DEST").expect("DEST");
    let htnk = rules.object("HTNK").expect("HTNK");
    let hornet = rules.object("HORNET").expect("HORNET");
    let gatech = rules.object("GATECH").expect("GATECH");
    let e1 = rules.object("E1").expect("E1");

    // Single-slot unit: every non-aircraft class selects slot 0 (primary).
    let surface = target_facts(dest, TechnoKind::Unit, false, LandType::Water, false);
    let land_vehicle = target_facts(htnk, TechnoKind::Unit, false, LandType::Clear, false);
    let building = target_facts(gatech, TechnoKind::Building, false, LandType::Clear, false);
    let infantry = target_facts(e1, TechnoKind::Infantry, false, LandType::Clear, false);
    let aircraft = target_facts(hornet, TechnoKind::Aircraft, true, LandType::Clear, false);
    assert_eq!(select_slot(&rules, &attacker, unit, &surface), 0, "surface ship -> ASMLauncher");
    assert_eq!(select_slot(&rules, &attacker, unit, &land_vehicle), 0, "land vehicle -> ASMLauncher");
    assert_eq!(select_slot(&rules, &attacker, unit, &building), 0, "building -> ASMLauncher");
    assert_eq!(select_slot(&rules, &attacker, unit, &infantry), 0, "infantry -> ASMLauncher");
    // With no secondary the ladder returns primary; legality refuses the air shot.
    assert_eq!(select_slot(&rules, &attacker, unit, &aircraft), 0);

    // Live selector against real entities agrees and the fire-legality gate
    // rejects high-flying aircraft because ASMMissile has AA=no.
    let terrain = test_grid(24, 24, |rx, ry| ResolvedTerrainCell {
        land_type: LandType::Clear.as_index(),
        ..test_clear_cell(rx, ry)
    });
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let asmveh_type = interner.intern("ASMVEH");
    let dest_type = interner.intern("DEST");
    let htnk_type = interner.intern("HTNK");
    let gatech_type = interner.intern("GATECH");
    let hornet_type = interner.intern("HORNET");

    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "ASMVEH", 10, 10, 320, american_id, asmveh_type),
    );
    let ship_id = insert_live(
        &mut entities,
        marked_entity(2, "DEST", 12, 10, 600, soviet_id, dest_type),
    );
    let tank_id = insert_live(
        &mut entities,
        marked_entity(3, "HTNK", 11, 10, 300, soviet_id, htnk_type),
    );
    let mut building_entity =
        marked_entity(4, "GATECH", 9, 10, 1000, soviet_id, gatech_type);
    building_entity.set_category_for_test(EntityCategory::Structure);
    building_entity.set_is_voxel_for_test(false);
    let building_id = insert_live(&mut entities, building_entity);
    let mut hornet_entity = marked_entity(5, "HORNET", 14, 10, 200, soviet_id, hornet_type);
    hornet_entity.set_category_for_test(EntityCategory::Aircraft);
    hornet_entity.set_is_voxel_for_test(false);
    let aircraft_id = insert_marked(&mut entities, hornet_entity);
    entities
        .get_mut(aircraft_id)
        .expect("aircraft live")
        .position
        .set_exact_z_leptons_for_test(Some(1500));

    // Point the hull east at the aircraft so the facing gate does not mask
    // the T38 AA=no legality refusal.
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
    *entities.body_facing_mut_for_test(attacker_id).expect("body facing") =
        crate::sim::movement::FacingClass::new(facing, 0);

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
    assert_eq!(select_live(ship_id), (0, "ASMLauncher", "ASMWH".to_string(), 300));
    assert_eq!(select_live(tank_id), (0, "ASMLauncher", "ASMWH".to_string(), 300));
    assert_eq!(select_live(building_id), (0, "ASMLauncher", "ASMWH".to_string(), 300));

    // Build a Simulation-shaped world for FireSubject (high aircraft vs land).
    let mut sim = Simulation::new();
    sim.interner = interner;
    sim.substrate.entities = entities;
    sim.map.resolved_terrain = Some(terrain);
    let fire_error = |target_id: u64| {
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
            obj: rules.object("ASMVEH").expect("ASMVEH"),
            target: Some(TargetKind::Entity(target_id)),
            weapon_index: 0,
        }
        .fire_error(false)
    };
    let air_code = fire_error(aircraft_id);
    assert_eq!(
        air_code,
        crate::sim::combat::fire_error::FireError::Illegal,
        "AA=no projectile refuses a high-flying aircraft"
    );
    for ground_id in [ship_id, tank_id, building_id] {
        assert_ne!(
            fire_error(ground_id),
            crate::sim::combat::fire_error::FireError::Illegal,
            "AG=yes projectile admits ground/water target {ground_id}"
        );
    }
}

#[test]
fn asmveh_mod_smoke_damage_path() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form());
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let asmveh_type = interner.intern("ASMVEH");
    let dest_type = interner.intern("DEST");
    let gatech_type = interner.intern("GATECH");
    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "ASMVEH", 10, 10, 320, american_id, asmveh_type),
    );
    let ship_id = insert_live(
        &mut entities,
        marked_entity(2, "DEST", 12, 10, 600, soviet_id, dest_type),
    );
    let elite_ship_id = insert_live(
        &mut entities,
        marked_entity(4, "DEST", 20, 10, 600, soviet_id, dest_type),
    );
    let mut building_entity =
        marked_entity(3, "GATECH", 9, 10, 1000, soviet_id, gatech_type);
    building_entity.set_category_for_test(EntityCategory::Structure);
    building_entity.set_is_voxel_for_test(false);
    let building_id = insert_live(&mut entities, building_entity);

    // Native percent parsing chops 110% one ULP below 1.1
    // (`warhead_type.rs` keeps the chopped f64), so the damage kernel's
    // ftol truncates 300 * 1.1 -> 329 (design's 330) and 400 * 1.1 -> 439.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        ship_id,
        12,
        10,
        "ASMLauncher",
    );
    let ship_after = entities.health(ship_id).unwrap().current();

    // Elite 400 damage x ~110% vs heavy truncates to 439 (design's 440) on a
    // fresh target so the 300-damage hit does not already sink it.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        elite_ship_id,
        20,
        10,
        "ASMLauncherE",
    );
    let ship_elite_after = entities.health(elite_ship_id).unwrap().current();

    // Building (wood armour): 300 x ~85% removes about 255.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        building_id,
        9,
        10,
        "ASMLauncher",
    );
    let building_after = entities.health(building_id).unwrap().current();
    let building_damage = 1000 - building_after;
    assert_eq!(ship_after, 600 - 329, "300 damage at ~110% vs heavy = 330");
    assert_eq!(
        ship_elite_after,
        600 - 439,
        "400 damage at ~110% vs heavy = 440"
    );
    assert!(
        (254..=255).contains(&building_damage),
        "300 damage at ~85% vs wood should remove ~255 HP, removed {building_damage}"
    );

    // Weak vs infantry: 300 x 5% (none) or 15% (flak) on the stub's heavy
    // E1 is 30% = 90; check a flak-armour infantry target instead is covered
    // by the Verses table assertions in the rules smoke test.
}

#[test]
fn asmveh_mod_smoke_cold_launch_spawn_and_homing() {
    let rules = fixture_rules(true);
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let asmveh_type = interner.intern("ASMVEH");
    let dest_type = interner.intern("DEST");
    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "ASMVEH", 10, 10, 320, american_id, asmveh_type),
    );
    let target_id = insert_live(
        &mut entities,
        marked_entity(2, "DEST", 12, 10, 600, soviet_id, dest_type),
    );
    install_entity_attack_target_for_test(&mut entities, attacker_id, target_id);
    align_attackers_to_targets(&mut entities);
    let result = tick(&mut entities, &rules, &mut interner, 0, &mut SimRng::new(7));
    let spawn = result
        .projectile_spawns
        .first()
        .expect("ASMVEH fires ASMMissile at a surface ship");
    assert_eq!(
        spawn.velocity.integer_projection(),
        ProjectileCoord::new(0, 0, 32),
        "a cold-launched ASMMissile spawns moving straight up"
    );
    assert_eq!(spawn.speed_leptons_per_frame, 32);
    let guidance = spawn.guidance.expect("ROT > 0 carries guidance");
    assert_eq!(guidance.rot, 20);
    assert_eq!(guidance.course_lock_duration, 20);
    assert_eq!(guidance.acceleration, 2);
    assert_eq!(guidance.cold_launch_frames_remaining, 36);
    assert_eq!(guidance.cold_launch_speed, 32);

    let mut store = crate::sim::projectile::ProjectileStore::new();
    let id = store.spawn(100, spawn.clone());
    let start = store.get(id).unwrap().position();
    let mut target_positions = BTreeMap::new();
    target_positions.insert(target_id, spawn.initial_target_position);
    let dummy = crate::map::resolved_terrain::SharedCellDummy::default();
    for frame in 1..=36u32 {
        store
            .advance(frame, &target_positions, None, &dummy, |_, _| None)
            .detonations
            .is_empty()
            .then_some(())
            .expect("no detonation during cold-launch ejection");
        let projectile = store.get(id).unwrap();
        assert_eq!(projectile.position().x, start.x);
        assert_eq!(projectile.position().y, start.y);
        assert_eq!(projectile.position().z, start.z + frame as i32 * 32);
        assert_eq!(
            projectile.guidance().unwrap().cold_launch_frames_remaining,
            36 - frame as i32
        );
    }
    let mut gained_horizontal = false;
    for frame in 37..=300u32 {
        store.advance(frame, &target_positions, None, &dummy, |_, _| None);
        let step = store.get(id).unwrap().velocity().integer_projection();
        if step.x != 0 || step.y != 0 {
            gained_horizontal = true;
            break;
        }
    }
    assert!(
        gained_horizontal,
        "after 36 ejection frames the ASMMissile homes toward its target"
    );
}

#[test]
fn asmveh_mod_smoke_art() {
    let art_ini = IniFile::from_str(MOD_ART);
    let art = ArtRegistry::from_ini(&art_ini);
    let entry = art.get("ASMVEH").expect("[ASMVEH] art section parses");
    assert!(entry.voxel, "Voxel=yes");
    let model = entry.model.as_ref().expect("Model= and ModelSize= parse");
    assert_eq!(model.file, "ASMVEH.glb");
    assert_eq!(model.size, 380, "ModelSize=380");
    assert_eq!(model.voxels, None);
    assert_eq!(entry.turret_offset, [0, 0, 0], "no TurretOffset");
    assert_eq!(entry.effective_turret_offset(false), [0, 0, 0]);
    assert_eq!(entry.cameo_picture.as_deref(), Some("ASMVEHICON.png"));

    let missile = art
        .get("ASMMissileArt")
        .expect("[ASMMissileArt] art section parses");
    assert!(missile.voxel, "missile Voxel=yes");
    let missile_model = missile.model.as_ref().expect("missile Model= and ModelSize= parse");
    assert_eq!(missile_model.file, "ASMMissile.glb");
    assert_eq!(missile_model.size, 240, "missile ModelSize=240");

    // The same fixed art parses alongside the modded rules.
    let rules = fixture_rules(true);
    assert!(rules.object("ASMVEH").is_some());
}
