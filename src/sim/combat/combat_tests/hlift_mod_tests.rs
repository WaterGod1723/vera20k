//! Headless smoke tests for the shipped HLIFT Heavy Lift Helicopter mod data.
//!
//! The tests read the real files under `data/Mods/HLIFT` with `include_str!`
//! and `ModDefinition::read`, layer the rules/art additions onto a minimal
//! synthetic stock stub (no retail game data), and verify parsing, all-house
//! prerequisites, the 16-point transport hold with SizeLimit=6 heavy cargo,
//! Jumpjet transport fields, door-gun selection/legality, damage commit, art
//! parsing and a real spawned unit.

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
use crate::sim::passenger::PassengerCargo;
use crate::sim::pathfinding::PathGrid;
use crate::sim::production::owns_prerequisites;
use crate::sim::world::{Simulation, install_fixture_path_grid};
use crate::util::fixed_math::SimFixed;
use crate::util::ini_roots::IniRootConfig;

const MOD_TITLE: &str = "Heavy Lift Helicopter";
const MOD_DATA: &str = include_str!("../../../../data/Mods/HLIFT/hlift-rules.ini");
const MOD_ART: &str = include_str!("../../../../data/Mods/HLIFT/hlift-art.ini");
const RUNTIME_FILES: &[&str] = &[
    "mod.ini",
    "rules.ini",
    "art.ini",
    "hlift-rules.ini",
    "hlift-art.ini",
    "strings.ini",
    "strings.zh-CN.ini",
    "HLIFT.glb",
    "HLIFT.mask.png",
    "HLIFTICON.png",
];

/// Minimal synthetic stock rules: the six prerequisite buildings, a heavy
/// tank, a light-armour aircraft, an infantryman, and the stock SA/SSA
/// warheads used by the door gun. Nothing else from retail data is needed.
const STOCK_STUB: &str = "\
[General]
FixtureOnly=1
PrerequisitePower=GAPOWR
PrerequisiteFactory=GAWEAP,NAWEAP,YAWEAP
PrerequisiteBarracks=GAPILE
PrerequisiteRadar=GAAIRC
PrerequisiteTech=GATECH,NATECH,YATECH
PrerequisiteProc=GAREFN

[Countries]
0=Americans

[BuildingTypes]
0=GAWEAP
1=GATECH
2=NAWEAP
3=NATECH
4=YAWEAP
5=YATECH

[InfantryTypes]
0=E1

[VehicleTypes]
0=HTNK

[AircraftTypes]
0=HORNET

[Warheads]
0=SA
1=SSA

[GAWEAP]
Strength=1000
Armor=wood
Factory=UnitType

[GATECH]
Strength=1000
Armor=wood

[NAWEAP]
Strength=1000
Armor=wood
Factory=UnitType

[NATECH]
Strength=1000
Armor=wood

[YAWEAP]
Strength=1000
Armor=wood
Factory=UnitType

[YATECH]
Strength=1000
Armor=wood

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

[SA]
CellSpread=0
PercentAtMax=1
Verses=100%,80%,80%,50%,25%,25%,75%,50%,25%,100%,100%
InfDeath=1

[SSA]
CellSpread=0
PercentAtMax=1
Verses=100%,100%,100%,60%,40%,40%,75%,50%,25%,100%,100%
InfDeath=1
";

/// Parse the shipped rules additions on `stub` with the fixed art additions.
fn fixture_rules_with(stub: &str, ares_on: bool) -> RuleSet {
    let _ares = read_ares_way(ares_on);
    let mut ini = IniFile::from_str(stub);
    ini.merge(&IniFile::from_str(MOD_DATA));
    let art = IniFile::from_str(MOD_ART);
    RuleSet::from_ini_with_fixed_art_for_test(&ini, &art).expect("HLIFT fixture rules parse")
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
    let unit = rules.object("HLIFT").expect("HLIFT");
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
    let mut entity = GameEntity::test_default(1, "HLIFT", "Americans", 10, 10);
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

#[test]
fn hlift_mod_smoke_listing() {
    // This test module compiles into the root crate and nested workspace
    // crates, so locate the shipped mod folder from an ancestor manifest dir.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .map(|base| base.join("data/Mods/HLIFT"))
        .find(|candidate| candidate.join("mod.ini").is_file())
        .expect("data/Mods/HLIFT/mod.ini exists in the repository");
    let definition = ModDefinition::read(&dir).expect("HLIFT mod.ini is readable");
    assert_eq!(definition.name.as_deref(), Some(MOD_TITLE));
    assert_eq!(definition.version.as_deref(), Some("1.0"));
    assert_eq!(definition.author.as_deref(), Some("VERA20K contributors"));
    assert!(
        definition
            .about
            .as_deref()
            .is_some_and(|about| about.contains("16 infantry")
                && about.contains("Size 6")
                && about.contains("Battle Lab")
                && about.contains("slung visibly beneath the hull")),
        "mod.ini has the 16-cargo/Size 6 Battle Lab and slung-vehicle About line"
    );
    assert_eq!(definition.title("HLIFT"), "Heavy Lift Helicopter 1.0");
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
    assert!(rules_root.contains("2=hlift-rules.ini"));
    let art_root = std::fs::read_to_string(dir.join("art.ini")).expect("art.ini readable");
    assert!(art_root.contains("1=artmd.ini"));
    assert!(art_root.contains("2=hlift-art.ini"));
    // The standalone mod is independent of the other unit mod folders.
    for name in RUNTIME_FILES {
        let text = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
        for other in ["T055", "ASMVEH", "RVAN", "MHELI"] {
            assert!(
                !text.contains(other),
                "{name} must not reference {other}"
            );
        }
    }
}

#[test]
fn hlift_mod_smoke_rules_and_door_gun() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form(), "Ares fixture reads rules the Ares way");

    let unit = rules.object("HLIFT").expect("HLIFT is registered");
    assert_eq!(unit.category, ObjectCategory::Vehicle);
    assert_eq!(unit.strength, 400);
    assert!(unit.armor.eq_ignore_ascii_case("light"));
    assert_eq!(unit.cost, 1750);
    assert_eq!(unit.soylent, 875);
    assert_eq!(unit.points, 30);
    assert_eq!(unit.tech_level, 8);
    assert_eq!(unit.speed, 11);
    assert_eq!(unit.sight, 7);
    assert_eq!(unit.sensors_sight, 0);
    assert!(!unit.naval);
    assert!(!unit.underwater);
    assert!(!unit.has_turret, "Turret=no");
    assert_eq!(unit.turret_count, 0);
    assert!(!unit.crusher);
    assert!(unit.trainable);
    assert_eq!(unit.threat_posed, 15);
    assert!(unit.jumpjet, "JumpJet=yes");
    assert!(unit.landable, "Landable=yes: the transport can land and load");
    assert!(unit.considered_aircraft, "ConsideredAircraft=yes");
    assert!(unit.hover_attack, "HoverAttack=yes");
    assert!(unit.crashable, "Crashable=yes");
    assert_eq!(unit.passengers, 16, "Passengers=16");
    assert_eq!(unit.pip_scale, PipScale::Passengers);
    assert_eq!(unit.size_limit, 6.0, "SizeLimit=6 admits tanks and MCVs");
    assert_eq!(unit.walk_rate, 1, "WalkRate=1 advances the body clip in flight");
    assert_eq!(unit.idle_rate, 1, "IdleRate=1 advances the body clip while idle");
    assert_eq!(unit.locomotor, LocomotorKind::Jumpjet);
    assert_eq!(unit.speed_type, SpeedType::Hover);
    assert_eq!(unit.movement_zone, MovementZone::Fly);
    // Canonical lowercase Jumpjet* keys apply, including the slow heavy
    // turn/accel values the stock data misspells with a capital J.
    assert_eq!(unit.jumpjet_params.turn_rate, 3);
    assert_eq!(unit.jumpjet_params.speed, SimFixed::from_num(24));
    assert_eq!(unit.jumpjet_params.climb, 8.0);
    assert_eq!(unit.jumpjet_params.crash, 45.0);
    assert_eq!(unit.jumpjet_params.height, 500);
    assert_eq!(unit.jumpjet_params.accel, 6.0);
    assert_eq!(unit.jumpjet_params.wobbles, 0.01);
    assert_eq!(unit.jumpjet_params.deviation, 1);
    assert!(!unit.jumpjet_params.no_wobbles);
    assert!(unit.secondary_targets.is_empty(), "no SecondaryTargets key");

    assert_eq!(unit.primary(), Some("HLiftGun"));
    assert_eq!(unit.elite_primary(), Some("HLiftGunE"));
    assert_eq!(unit.secondary(), None, "single defensive door gun only");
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
        (181, 68, 75),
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
            "HLIFT Owner includes {country}"
        );
    }

    let weapon = |id: &str| {
        rules
            .weapon(id)
            .unwrap_or_else(|| panic!("weapon {id} exists"))
    };
    let gun = weapon("HLiftGun");
    assert_eq!(
        (gun.damage, gun.rof, gun.range_leptons, gun.burst),
        (30, 30, 6 * 256, 1)
    );
    assert_eq!(gun.projectile.as_deref(), Some("HLiftGunProj"));
    assert_eq!(gun.warhead.as_deref(), Some("SA"));
    assert!(gun.omni_fire, "OmniFire=yes");
    let gun_e = weapon("HLiftGunE");
    assert_eq!(
        (gun_e.damage, gun_e.rof, gun_e.range_leptons, gun_e.burst),
        (35, 30, 6 * 256, 1)
    );
    assert_eq!(gun_e.projectile.as_deref(), Some("HLiftGunProj"));
    assert_eq!(gun_e.warhead.as_deref(), Some("SSA"));
    assert!(gun_e.omni_fire, "OmniFire=yes");
    assert_eq!(
        weapon_for_index(unit, 200, 0).map(|record| record.weapon_id),
        Some(Some("HLiftGunE")),
        "elite veterancy resolves the elite door gun"
    );
    assert_eq!(
        weapon_for_index(unit, 200, 1).and_then(|record| record.weapon_id),
        None,
        "the second fixed slot names no weapon"
    );

    let projectile = rules
        .weapon_projectile(gun)
        .expect("HLiftGunProj resolves");
    assert_eq!(projectile.id, "HLiftGunProj");
    assert!(!projectile.aa, "AA=no: cannot engage aircraft");
    assert!(projectile.ag, "AG=yes: engages ground and surface targets");
    assert!(projectile.inviso, "Inviso=yes");
    assert_eq!(projectile.image.as_deref(), Some("none"));
    assert_eq!(projectile.rot, 0);
    assert!(!projectile.proximity);
    assert!(!projectile.shadow);
    assert!(!projectile.subject_to_cliffs);
    assert!(!projectile.subject_to_elevation);
    assert!(!projectile.subject_to_walls);

    assert_eq!(
        rules.weapon_warhead(gun).map(|warhead| warhead.id.as_str()),
        Some("SA"),
        "normal door gun uses the stock anti-infantry warhead"
    );
    assert_eq!(
        rules
            .weapon_warhead(weapon("HLiftGunE"))
            .map(|warhead| warhead.id.as_str()),
        Some("SSA"),
        "elite door gun uses the stock elite warhead"
    );
    let sa = rules.weapon_warhead(gun).expect("SA resolves");
    let multiplier = |warhead: &crate::rules::warhead_type::WarheadType, armor: usize| {
        f64::from_bits(
            warhead
                .interaction(ArmorId::from_index(armor))
                .multiplier()
                .bits(),
        )
    };
    assert!((multiplier(sa, 0) - 1.0).abs() < 1e-9, "SA vs none 100%");
    assert!((multiplier(sa, 5) - 0.25).abs() < 1e-9, "SA vs heavy 25%");

    // Stock (Ares-off) read agrees on the transport and jumpjet data.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let stock_unit = stock.object("HLIFT").expect("stock HLIFT");
    assert_eq!(stock_unit.strength, 400);
    assert_eq!(stock_unit.passengers, 16);
    assert_eq!(stock_unit.size_limit, 6.0);
    assert_eq!(stock_unit.walk_rate, 1);
    assert_eq!(stock_unit.idle_rate, 1);
    assert!(stock_unit.landable);
    assert!(stock_unit.jumpjet);
    assert_eq!(stock_unit.jumpjet_params.speed, SimFixed::from_num(24));
    assert_eq!(stock_unit.jumpjet_params.turn_rate, 3);
    assert_eq!(stock_unit.jumpjet_params.accel, 6.0);
}

#[test]
fn hlift_mod_smoke_buildable_by_every_side() {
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
fn hlift_mod_smoke_cargo_capacity_and_heavy_units() {
    let rules = fixture_rules(true);
    let unit = rules.object("HLIFT").expect("HLIFT");
    let capacity = unit.passengers;
    let size_limit = unit.size_limit;
    assert_eq!(capacity, 16, "Passengers=16 is the total cargo size budget");
    assert_eq!(size_limit, 6.0, "SizeLimit=6 admits Size 3 tanks and Size 6 MCVs");

    // The native CargoClass gate admits sixteen Size=1 infantry and refuses
    // the seventeenth; Size=2 heavy infantry uses two slots, so eight fit.
    let mut total = 0;
    for _ in 0..16 {
        assert!(PassengerCargo::size_fits_transport(
            total,
            1.0,
            capacity,
            size_limit
        ));
        total += 1;
    }
    assert!(
        !PassengerCargo::size_fits_transport(total, 1.0, capacity, size_limit),
        "seventeenth Size=1 infantry must be refused"
    );
    let mut heavy_total = 0;
    for _ in 0..8 {
        assert!(PassengerCargo::size_fits_transport(
            heavy_total,
            2.0,
            capacity,
            size_limit
        ));
        heavy_total += 2;
    }
    assert!(
        !PassengerCargo::size_fits_transport(heavy_total, 2.0, capacity, size_limit),
        "ninth Size=2 infantryman must be refused"
    );

    // Size 3 tanks fit under SizeLimit=6 and share the 16-point hold: five
    // tanks use 15 points and a sixth (18) is refused.
    let mut tank_total = 0;
    for _ in 0..5 {
        assert!(PassengerCargo::size_fits_transport(
            tank_total,
            3.0,
            capacity,
            size_limit
        ));
        tank_total += 3;
    }
    assert_eq!(tank_total, 15);
    assert!(
        !PassengerCargo::size_fits_transport(tank_total, 3.0, capacity, size_limit),
        "sixth Size=3 tank exceeds the 16-point hold"
    );

    // Size 6 MCVs/heavy units fit individually; two use 12 points and a third
    // (18) is refused. Size 7 exceeds SizeLimit=6 even in an empty hold.
    let mut mcv_total = 0;
    for _ in 0..2 {
        assert!(PassengerCargo::size_fits_transport(
            mcv_total,
            6.0,
            capacity,
            size_limit
        ));
        mcv_total += 6;
    }
    assert_eq!(mcv_total, 12);
    assert!(
        !PassengerCargo::size_fits_transport(mcv_total, 6.0, capacity, size_limit),
        "third Size=6 heavy unit exceeds the 16-point hold"
    );
    assert!(PassengerCargo::size_fits_transport(0, 6.0, capacity, size_limit));
    assert!(
        !PassengerCargo::size_fits_transport(0, 7.0, capacity, size_limit),
        "Size=7 exceeds SizeLimit=6"
    );
    let empty = PassengerCargo::new(capacity as u32, size_limit);
    assert!(empty.can_accept(6.0));
    assert!(!empty.can_accept(7.0));
}

#[test]
fn hlift_mod_smoke_weapon_selection_and_legality() {
    let rules = fixture_rules(true);
    let attacker = attacker_entity();
    let unit = rules.object("HLIFT").expect("HLIFT");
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
            "HLIFT has only the primary door-gun slot"
        );
    }

    // Live selector against real entities agrees; fire legality then refuses
    // the high-flying aircraft because the door-gun projectile is AA=no.
    let terrain = test_grid(24, 24, |rx, ry| ResolvedTerrainCell {
        land_type: LandType::Clear.as_index(),
        ..test_clear_cell(rx, ry)
    });
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let hlift_type = interner.intern("HLIFT");
    let htnk_type = interner.intern("HTNK");
    let gatech_type = interner.intern("GATECH");
    let hornet_type = interner.intern("HORNET");

    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "HLIFT", 10, 10, 400, american_id, hlift_type),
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
        (0, "HLiftGun", "SA".to_string(), 30)
    );
    assert_eq!(
        select_live(building_id),
        (0, "HLiftGun", "SA".to_string(), 30)
    );
    assert_eq!(
        select_live(aircraft_id),
        (0, "HLiftGun", "SA".to_string(), 30),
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
            obj: rules.object("HLIFT").expect("HLIFT"),
            target: Some(TargetKind::Entity(target_id)),
            weapon_index,
        }
        .fire_error(false)
    };
    assert_eq!(
        fire_error(aircraft_id, 0),
        crate::sim::combat::fire_error::FireError::Illegal,
        "AA=no door gun refuses a high-flying aircraft"
    );
    for ground_id in [tank_id, building_id] {
        assert_ne!(
            fire_error(ground_id, 0),
            crate::sim::combat::fire_error::FireError::Illegal,
            "AG=yes door gun admits ground target {ground_id}"
        );
    }
}

#[test]
fn hlift_mod_smoke_damage_path() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form());
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let hlift_type = interner.intern("HLIFT");
    let e1_type = interner.intern("E1");
    let htnk_type = interner.intern("HTNK");
    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "HLIFT", 10, 10, 400, american_id, hlift_type),
    );
    let infantry_id = insert_live(
        &mut entities,
        marked_entity(2, "E1", 11, 10, 125, soviet_id, e1_type),
    );
    let tank_id = insert_live(
        &mut entities,
        marked_entity(3, "HTNK", 11, 11, 400, soviet_id, htnk_type),
    );

    // Door gun vs unarmoured infantry: 30 damage x 100% = 30.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        infantry_id,
        11,
        10,
        "HLiftGun",
    );
    let after_gun = entities.health(infantry_id).unwrap().current();
    assert_eq!(after_gun, 95, "30 damage removes 30 HP from unarmoured E1");

    // Elite door gun uses SSA (100% vs none): 35 damage = 35.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        infantry_id,
        11,
        10,
        "HLiftGunE",
    );
    let after_elite = entities.health(infantry_id).unwrap().current();
    assert_eq!(after_elite, 60, "35 damage removes 35 HP from unarmoured E1");

    // vs heavy armour SA does 25%: 30 x 25% = 7 (native truncation); the
    // elite SSA warhead does 40%: 35 x 40% = 14, still weak against tanks.
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        tank_id,
        11,
        11,
        "HLiftGun",
    );
    let after_tank = entities.health(tank_id).unwrap().current();
    let gun_damage = 400 - after_tank;
    assert!(
        (7..=8).contains(&gun_damage),
        "30 x 25% vs heavy should remove 7-8 HP, removed {gun_damage}"
    );
    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        tank_id,
        11,
        11,
        "HLiftGunE",
    );
    let after_tank_elite = entities.health(tank_id).unwrap().current();
    let elite_damage = after_tank - after_tank_elite;
    assert!(
        (13..=14).contains(&elite_damage),
        "35 x 40% vs heavy should remove 13-14 HP, removed {elite_damage}"
    );
}

#[test]
fn hlift_mod_smoke_spawn_capacity_and_art() {
    let art_ini = IniFile::from_str(MOD_ART);
    let art = ArtRegistry::from_ini(&art_ini);
    let entry = art.get("HLIFT").expect("[HLIFT] art section parses");
    assert!(entry.voxel, "Voxel=yes");
    let model = entry.model.as_ref().expect("Model= and ModelSize= parse");
    assert_eq!(model.file, "HLIFT.glb");
    assert_eq!(model.size, 760, "ModelSize=760");
    assert_eq!(model.voxels, None);
    assert_eq!(entry.turret_offset, [0, 0, 0], "no TurretOffset");
    assert_eq!(entry.effective_turret_offset(false), [0, 0, 0]);
    assert_eq!(entry.cameo_picture.as_deref(), Some("HLIFTICON.png"));
    assert_eq!(
        entry.sling_cargo,
        crate::rules::art_data::SlingCargoArt {
            enabled: true,
            offset: [-230, 0, -200],
            spacing: [230, 170],
            columns: 2,
            max: 5,
            ropes: true,
        },
        "vehicles sling visibly beneath the hull with cables"
    );

    let rules = fixture_rules(true);
    assert!(rules.object("HLIFT").is_some());

    // Spawn a real HLIFT on a clear fixture map: JumpJet=yes with the stock
    // Jumpjet locomotor must instantiate a live transport with its 16-seat hold.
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
        .spawn_object("HLIFT", "Americans", 10, 10, 0, &rules)
        .expect("HLIFT spawns");
    let entity = sim.substrate.entities.get(id).expect("HLIFT entity");
    assert_eq!(entity.type_ref(), sim.interner.intern("HLIFT"));
    assert_eq!(
        sim.substrate
            .entities
            .health(id)
            .expect("spawned HLIFT has health")
            .current(),
        400,
        "spawned HLIFT is live at full strength"
    );
    let hold = entity
        .passenger_role()
        .cargo()
        .expect("HLIFT spawns with a transport hold");
    assert_eq!(hold.capacity(), 16);
    assert_eq!(hold.size_limit(), 6.0);
    assert_eq!(hold.count(), 0);
    assert!(hold.can_accept(1.0));
    assert!(hold.can_accept(6.0));
    assert!(!hold.can_accept(7.0));
}
