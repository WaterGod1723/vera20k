//! Headless smoke tests for the shipped Type 055 Destroyer mod data.
//!
//! The tests read the real files under `data/Mods/Type055` with `include_str!`
//! and `ModDefinition::read`, layer the rules/art additions onto a minimal
//! synthetic stock stub (no retail game data), and drive production parsing,
//! prerequisite checking, weapon selection and damage commit code.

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
use crate::rules::secondary_targets::SecondaryTargetMask;
use crate::rules::terrain_rules::LandType;
use crate::sim::combat::combat_weapon::{
    TargetFacts, TargetFlight, TechnoKind, attacker_facts, select_weapon_against, weapon_for_index,
    what_weapon_should_i_use,
};
use crate::sim::house_state::HouseState;
use crate::sim::production::owns_prerequisites;
use crate::sim::world::Simulation;
use crate::util::ini_roots::IniRootConfig;

const MOD_TITLE: &str = "Type 055 Destroyer";
const MOD_DATA: &str = include_str!("../../../../data/Mods/Type055/t055-data.ini");
const MOD_GRAPHICS: &str = include_str!("../../../../data/Mods/Type055/t055-graphics.ini");

/// Minimal synthetic stock rules: the six prerequisite buildings, a surface
/// ship, a submerged submarine, a light-armour aircraft, and a stock warhead.
/// Nothing else from retail data is needed to parse the mod's additions.
const STOCK_STUB: &str = "\
[General]\n\
PrerequisitePower=GAPOWR\n\
PrerequisiteFactory=GAYARD,NAYARD,YAYARD\n\
PrerequisiteBarracks=GAPILE\n\
PrerequisiteRadar=GAAIRC\n\
PrerequisiteTech=GATECH,NATECH,YATECH\n\
PrerequisiteProc=GAREFN\n\
\n\
[BuildingTypes]\n\
0=GAYARD\n1=GATECH\n2=NAYARD\n3=NATECH\n4=YAYARD\n5=YATECH\n\
\n\
[InfantryTypes]\n\
0=E1\n\
\n\
[VehicleTypes]\n\
0=DEST\n1=TYPH\n2=HTNK\n\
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
[GAYARD]\nStrength=1000\nArmor=wood\nNaval=yes\nFactory=UnitType\n\
[GATECH]\nStrength=1000\nArmor=wood\n\
[NAYARD]\nStrength=1000\nArmor=wood\nNaval=yes\nFactory=UnitType\n\
[NATECH]\nStrength=1000\nArmor=wood\n\
[YAYARD]\nStrength=1000\nArmor=wood\nNaval=yes\nFactory=UnitType\n\
[YATECH]\nStrength=1000\nArmor=wood\n\
[DEST]\nStrength=600\nArmor=heavy\nSpeed=6\nNaval=yes\nSpeedType=Float\nMovementZone=Water\n\
[TYPH]\nStrength=600\nArmor=heavy\nSpeed=4\nNaval=yes\nUnderwater=yes\nSpeedType=Float\nMovementZone=Water\n\
[HTNK]\nStrength=300\nArmor=heavy\nSpeed=6\n\
[E1]\nStrength=600\nArmor=heavy\nSpeed=4\n\
[HORNET]\nStrength=200\nArmor=light\nSpeed=14\n\
[SA]\nVerses=100%,100%,100%,90%,70%,25%,100%,25%,25%,0%,0%\n";

/// Parse the shipped rules additions on `stub` with the fixed art additions.
fn fixture_rules_with(stub: &str, ares_on: bool) -> RuleSet {
    let _ares = read_ares_way(ares_on);
    let mut ini = IniFile::from_str(stub);
    ini.merge(&IniFile::from_str(MOD_DATA));
    let art = IniFile::from_str(MOD_GRAPHICS);
    RuleSet::from_ini_with_fixed_art_for_test(&ini, &art).expect("Type 055 fixture rules parse")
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
    let unit = rules.object("T055").expect("T055");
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
    let mut entity = GameEntity::test_default(1, "T055", "Americans", 10, 10);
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
fn type055_mod_smoke_listing() {
    // This test module is compiled both into the root crate and into nested
    // workspace crates (whose CARGO_MANIFEST_DIR is not the repository root),
    // so locate the shipped mod folder from the nearest ancestor that has it.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .map(|base| base.join("data/Mods/Type055"))
        .find(|candidate| candidate.join("mod.ini").is_file())
        .expect("data/Mods/Type055/mod.ini exists in the repository");
    let definition = ModDefinition::read(&dir).expect("Type 055 mod.ini is readable");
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
    assert_eq!(definition.title("Type055"), "Type 055 Destroyer 1.0");
    assert!(definition.declares_loading());
    let resources = definition.resources(&IniRootConfig::default());
    assert_eq!(resources.ini.rules.as_deref(), Some("t055-rules.ini"));
    assert_eq!(resources.ini.art.as_deref(), Some("t055-art.ini"));
    assert!(resources.requires_ares);
    assert!(!resources.requires_kratos);
    assert!(!resources.requires_phobos);
}

#[test]
fn type055_mod_smoke_rules() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form(), "Ares fixture reads rules the Ares way");

    let unit = rules.object("T055").expect("T055 is registered");
    assert_eq!(unit.category, ObjectCategory::Vehicle);
    assert_eq!(unit.strength, 1200);
    assert!(unit.armor.eq_ignore_ascii_case("heavy"));
    assert_eq!(unit.cost, 2200);
    assert_eq!(unit.tech_level, 9);
    assert_eq!(unit.speed, 5);
    assert_eq!(unit.sight, 8);
    assert_eq!(unit.sensors_sight, 8);
    assert!(unit.naval);
    assert!(unit.has_turret);
    // A non-zero TurretCount switches to indexed gunner turrets, which ignore
    // Primary/Secondary and target-dependent selection; the single rotating
    // gun keeps the unset (0) count so Primary/Secondary stay live.
    assert_eq!(unit.turret_count, 0, "T055 must leave TurretCount unset");
    assert_eq!(
        unit.burst_delays,
        [30, -1, -1, -1],
        "BurstDelay0=30 staggers the two VLS missiles"
    );
    assert!(!unit.turret_spins);
    assert_eq!(unit.naval_targeting, 1);
    assert_eq!(
        unit.secondary_targets,
        SecondaryTargetMask::parse("naval,submerged,aircraft,vehicles,buildings")
    );
    assert!(unit.secondary_targets.contains(SecondaryTargetMask::NAVAL));
    assert!(unit.secondary_targets.contains(SecondaryTargetMask::SUBMERGED));
    assert!(unit.secondary_targets.contains(SecondaryTargetMask::AIRCRAFT));
    assert!(unit.secondary_targets.contains(SecondaryTargetMask::VEHICLES));
    assert!(unit.secondary_targets.contains(SecondaryTargetMask::BUILDINGS));
    assert!(!unit.secondary_targets.contains(SecondaryTargetMask::INFANTRY));
    assert!(!unit.secondary_targets.contains(SecondaryTargetMask::CELLS));
    assert_eq!(unit.locomotor, LocomotorKind::Ship);
    assert_eq!(unit.speed_type, SpeedType::Float);
    assert_eq!(unit.movement_zone, MovementZone::Water);
    assert_eq!(unit.primary(), Some("T055Gun"));
    assert_eq!(unit.secondary(), Some("T055VLS"));
    assert_eq!(unit.elite_primary(), Some("T055GunE"));
    assert_eq!(
        unit.elite_weapon_list
            .get(1)
            .and_then(|slot| slot.as_deref()),
        Some("T055VLSE")
    );
    assert_eq!(
        (
            unit.weapon_flh(0, false).forward,
            unit.weapon_flh(0, false).lateral,
            unit.weapon_flh(0, false).height
        ),
        (36, 0, 61),
        "PrimaryFireFLH is read from the ART section"
    );
    assert_eq!(
        (
            unit.weapon_flh(1, false).forward,
            unit.weapon_flh(1, false).lateral,
            unit.weapon_flh(1, false).height
        ),
        (98, 17, 54),
        "SecondaryFireFLH is the hull-fixed forward VLS cell in ART"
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
            "T055 Owner includes {country}"
        );
    }

    let weapon = |id: &str| {
        rules
            .weapon(id)
            .unwrap_or_else(|| panic!("weapon {id} exists"))
    };
    let gun = weapon("T055Gun");
    assert_eq!(
        (gun.damage, gun.rof, gun.range_leptons, gun.burst),
        (125, 45, 9 * 256, 1)
    );
    assert_eq!(gun.projectile.as_deref(), Some("T055Shell"));
    assert_eq!(gun.warhead.as_deref(), Some("T055HE"));
    assert_eq!(gun.anim, ["GUNFIRE"], "main gun carries the stock muzzle flash");
    let gun_elite = weapon("T055GunE");
    assert_eq!(
        (gun_elite.damage, gun_elite.rof, gun_elite.range_leptons),
        (150, 36, 9 * 256)
    );
    assert_eq!(gun_elite.projectile.as_deref(), Some("T055Shell"));
    assert_eq!(gun_elite.warhead.as_deref(), Some("T055HE"));
    assert_eq!(
        gun_elite.anim,
        ["GUNFIRE"],
        "elite main gun carries the stock muzzle flash"
    );
    let vls = weapon("T055VLS");
    assert_eq!(
        (vls.damage, vls.burst, vls.rof, vls.range_leptons),
        (200, 2, 150, 11 * 256)
    );
    assert_eq!(vls.projectile.as_deref(), Some("T055VLSMissile"));
    assert_eq!(vls.warhead.as_deref(), Some("T055VLSWH"));
    assert_eq!(vls.anim, ["T055VLSFlash"], "VLS carries the custom deck launch flash");
    let vls_elite = weapon("T055VLSE");
    assert_eq!(
        (
            vls_elite.damage,
            vls_elite.burst,
            vls_elite.rof,
            vls_elite.range_leptons
        ),
        (250, 2, 120, 11 * 256)
    );
    assert_eq!(
        vls_elite.anim,
        ["T055VLSFlash"],
        "elite VLS carries the custom deck launch flash"
    );

    let shell = rules
        .weapon_projectile(gun)
        .expect("T055Gun projectile resolves");
    assert_eq!(shell.id, "T055Shell");
    assert!(!shell.aa);
    assert!(shell.ag);
    assert!(shell.arcing, "T055Shell uses stock cannon arcing ballistics");
    assert!(!shell.inviso);
    assert!(!shell.shadow);
    assert!(shell.subject_to_cliffs);
    assert!(shell.subject_to_elevation);
    assert!(shell.subject_to_walls);

    // Regression: with Arcing=yes the FireAt launch solver pitches the shell
    // upward to the target instead of firing flat (0x3fff) and dropping short.
    let shell_launch = |arcing: bool| {
        crate::sim::projectile::launch::fireat_launch(
            crate::sim::projectile::launch::FireAtLaunch {
                delta: ProjectileCoord::new(5 * 256, 0, 0),
                speed: 100,
                vertical: false,
                homing: false,
                heading: None,
                radial_segments: 0,
                radial_index: 0,
                body_heading: 0,
                arcing,
                gravity: crate::sim::projectile::projectile_gravity(
                    rules.general.gravity,
                    None,
                    false,
                ),
                high_root: false,
                voxel_downward: None,
                building_pitch_height: None,
            },
        )
        .expect("shell launch resolves")
    };
    let aimed = shell_launch(true);
    assert!(
        f64::from_bits(aimed.velocity.z.bits()) > 0.0,
        "arcing shell must be launched with upward elevation, got z={}",
        f64::from_bits(aimed.velocity.z.bits())
    );
    let flat = shell_launch(false);
    assert!(
        f64::from_bits(flat.velocity.z.bits()).abs() < 1e-6,
        "non-arcing shell fires flat with zero vertical velocity"
    );
    assert!(f64::from_bits(aimed.velocity.z.bits()) > f64::from_bits(flat.velocity.z.bits()) + 1.0);

    let missile = rules
        .weapon_projectile(vls)
        .expect("T055VLS projectile resolves");
    assert_eq!(missile.id, "T055VLSMissile");
    assert!(missile.aa);
    assert!(missile.ag);
    assert_eq!(missile.arm, 2);
    assert!(!missile.proximity);
    assert_eq!(missile.rot, 20, "ROT=20 gives a slow V3-like turn");
    assert!(missile.cold_launch);
    assert_eq!(missile.cold_launch_speed, 14, "ColdLaunchSpeed=14");
    assert_eq!(missile.cold_launch_frames, 30, "ColdLaunchFrames=30");
    assert_eq!(missile.course_lock_duration, 15, "CourseLockDuration=15");
    assert_eq!(missile.acceleration, 2, "Acceleration=2");
    assert!(missile.ranged);
    assert!(!missile.shadow);
    assert_eq!(missile.trailer.as_deref(), Some("T055VLSSmoke"));
    assert_eq!(missile.spawn_delay, 1, "SpawnDelay=1 emits the launch puff");
    assert!(!missile.subject_to_cliffs);
    assert!(!missile.subject_to_elevation);
    assert!(!missile.subject_to_walls);

    let he = rules.weapon_warhead(gun).expect("T055Gun warhead resolves");
    assert_eq!(he.id, "T055HE");
    assert!(he.wall);
    assert!(he.wood);
    assert_eq!(he.cell_spread_f64, 0.5);
    assert_eq!(he.percent_at_max_f64, 0.5);
    let vls_wh = rules.weapon_warhead(vls).expect("T055VLS warhead resolves");
    assert_eq!(vls_wh.id, "T055VLSWH");
    assert_eq!(vls_wh.cell_spread_f64, 1.0);
    assert_eq!(vls_wh.percent_at_max_f64, 0.25);

    // Under Ares, the effective armor multipliers live in the Ares warhead
    // vector (interaction()); the stock Verses bytes stay available in the
    // stock-way read checked below.
    let he_expected = [
        0.25, 0.25, 0.40, 0.75, 0.85, 1.0, 0.80, 0.70, 0.80, 1.0, 1.0,
    ];
    let vls_expected = [1.0, 1.0, 1.0, 1.0, 0.85, 0.75, 0.50, 0.50, 0.50, 1.0, 1.0];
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
    for (actual, expected) in multipliers(he).into_iter().zip(he_expected) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "T055HE effective {actual} != {expected}"
        );
    }
    for (actual, expected) in multipliers(vls_wh).into_iter().zip(vls_expected) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "T055VLSWH effective {actual} != {expected}"
        );
    }

    // Stock (Ares-off) read fills the original Verses table byte-for-byte.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let stock_he = stock.warhead("T055HE").expect("stock T055HE");
    let stock_vls = stock.warhead("T055VLSWH").expect("stock T055VLSWH");
    for (actual, expected) in stock_he.verses_f64.into_iter().zip(he_expected) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "stock T055HE {actual} != {expected}"
        );
    }
    for (actual, expected) in stock_vls.verses_f64.into_iter().zip(vls_expected) {
        assert!(
            (actual - expected).abs() < 1e-9,
            "stock T055VLSWH {actual} != {expected}"
        );
    }
}

#[test]
fn type055_mod_smoke_buildable_by_every_side() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form());
    let mut interner = test_interner();
    assert_buildable(&rules, &mut interner, &["GAYARD", "GATECH"], true);
    assert_buildable(&rules, &mut interner, &["NAYARD", "NATECH"], true);
    assert_buildable(&rules, &mut interner, &["YAYARD", "YATECH"], true);
    assert_buildable(&rules, &mut interner, &["GAYARD"], false);
    assert_buildable(&rules, &mut interner, &["GATECH"], false);
    assert_buildable(&rules, &mut interner, &["GAYARD", "NATECH"], false);
    assert_buildable(&rules, &mut interner, &[], false);

    // With Ares off only stock Prerequisite= (the Allied pair) applies.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let mut stock_interner = test_interner();
    assert_buildable(&stock, &mut stock_interner, &["GAYARD", "GATECH"], true);
    assert_buildable(&stock, &mut stock_interner, &["NAYARD", "NATECH"], false);
    assert_buildable(&stock, &mut stock_interner, &["YAYARD", "YATECH"], false);
}

#[test]
fn type055_mod_smoke_fires_both_slots() {
    let rules = fixture_rules(true);
    let attacker = attacker_entity();
    let unit = rules.object("T055").expect("T055");
    let dest = rules.object("DEST").expect("DEST");
    let hornet = rules.object("HORNET").expect("HORNET");
    let typh = rules.object("TYPH").expect("TYPH");
    let htnk = rules.object("HTNK").expect("HTNK");
    let gatech = rules.object("GATECH").expect("GATECH");
    let e1 = rules.object("E1").expect("E1");
    assert!(typh.underwater, "fixture submarine has Underwater=yes");

    // Slot selection ladder: SecondaryTargets=naval,submerged,aircraft,
    // vehicles,buildings routes each listed class to VLS; infantry stays on
    // the 130 mm gun.
    let surface = target_facts(dest, TechnoKind::Unit, false, LandType::Water, false);
    let land_vehicle = target_facts(htnk, TechnoKind::Unit, false, LandType::Clear, false);
    let building = target_facts(gatech, TechnoKind::Building, false, LandType::Clear, false);
    let aircraft = target_facts(hornet, TechnoKind::Aircraft, true, LandType::Clear, false);
    let submarine = target_facts(typh, TechnoKind::Unit, false, LandType::Water, true);
    let infantry = target_facts(e1, TechnoKind::Infantry, false, LandType::Clear, false);
    assert_eq!(
        select_slot(&rules, &attacker, unit, &surface),
        1,
        "surface ship -> T055VLS"
    );
    assert_eq!(
        select_slot(&rules, &attacker, unit, &land_vehicle),
        1,
        "shore vehicle on land -> T055VLS"
    );
    assert_eq!(
        select_slot(&rules, &attacker, unit, &building),
        1,
        "building -> T055VLS"
    );
    assert_eq!(
        select_slot(&rules, &attacker, unit, &aircraft),
        1,
        "high aircraft -> T055VLS"
    );
    assert_eq!(
        select_slot(&rules, &attacker, unit, &submarine),
        1,
        "submerged submarine -> T055VLS"
    );
    assert_eq!(
        select_slot(&rules, &attacker, unit, &infantry),
        0,
        "infantry stays on the 130 mm T055Gun"
    );

    // The live SelectWeapon path against real entities on a water map agrees
    // for the surface ship and the underwater submarine.
    let terrain = test_grid(24, 24, |rx, ry| ResolvedTerrainCell {
        land_type: LandType::Water.as_index(),
        ..test_clear_cell(rx, ry)
    });
    let sim = Simulation::new();
    // Entities built with `GameEntity::test_default` intern their owner/type
    // names into the thread-local test interner; keep every entity in this
    // block on one interner so type and house lookups cannot disagree.
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let t055_type = interner.intern("T055");
    let dest_type = interner.intern("DEST");
    let typh_type = interner.intern("TYPH");
    let hornet_type = interner.intern("HORNET");
    let mut live_attacker = attacker.clone();
    live_attacker.set_owner_for_test(american_id);
    live_attacker.set_type_ref_for_test(t055_type);
    let mut entities = EntityStore::new();
    insert_live(
        &mut entities,
        marked_entity(1, "T055", 10, 10, 600, american_id, t055_type),
    );
    let dest_id = insert_live(
        &mut entities,
        marked_entity(2, "DEST", 12, 10, 600, soviet_id, dest_type),
    );
    let typh_id = insert_live(
        &mut entities,
        marked_entity(3, "TYPH", 12, 12, 600, soviet_id, typh_type),
    );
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
    let surface_shot = select_live(dest_id);
    assert_eq!(surface_shot.0, 1, "surface ship now selects the VLS slot");
    assert_eq!(surface_shot.1, "T055VLS");
    assert_eq!(surface_shot.2, "T055VLSWH");
    assert_eq!(surface_shot.3, 200);
    let sub_shot = select_live(typh_id);
    assert_eq!(sub_shot.0, 1, "submerged target never resolves to slot 0");
    assert_eq!(sub_shot.1, "T055VLS");
    assert_eq!(sub_shot.2, "T055VLSWH");

    // Apply the selected weapons through the detonation/damage path.
    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "T055", 10, 10, 600, american_id, t055_type),
    );
    let ship_id = insert_live(
        &mut entities,
        marked_entity(10, "DEST", 5, 5, 600, soviet_id, dest_type),
    );
    let mut hornet_entity = marked_entity(11, "HORNET", 15, 5, 600, soviet_id, hornet_type);
    hornet_entity.set_category_for_test(EntityCategory::Aircraft);
    hornet_entity.set_is_voxel_for_test(false);
    // Airborne area scans only visit marked aircraft.
    let aircraft_id = insert_marked(&mut entities, hornet_entity);
    let sub_id = insert_live(
        &mut entities,
        marked_entity(12, "TYPH", 20, 5, 600, soviet_id, typh_type),
    );
    let e1_type = interner.intern("E1");
    let mut e1_entity = marked_entity(13, "E1", 6, 6, 600, soviet_id, e1_type);
    e1_entity.set_category_for_test(EntityCategory::Infantry);
    let infantry_id = insert_live(&mut entities, e1_entity);

    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        ship_id,
        5,
        5,
        "T055Gun",
    );
    let ship_after = entities.health(ship_id).unwrap().current();
    assert_eq!(ship_after, 475, "125 gun damage at 100% vs heavy");

    detonate_weapon(
        &rules,
        &mut entities,
        &mut interner,
        attacker_id,
        infantry_id,
        6,
        6,
        "T055Gun",
    );
    let infantry_after = entities.health(infantry_id).unwrap().current();
    assert_eq!(infantry_after, 475, "infantry target also takes full gun damage");

    // The headless detonation helper has no map occupancy, so it cannot run
    // the airborne area scan; apply the aircraft burst through the same
    // damage-commit owner with the selected T055VLSWH warhead instead.
    let mut houses = computer_houses(&[soviet_id, american_id]);
    let american_house = Some(american_id);
    let vls_warhead_ref = interner.intern("T055VLSWH");
    for _ in 0..2 {
        let event = EntityDamageEvent::direct_receiver(
            aircraft_id,
            200,
            0,
            attacker_id,
            american_house,
            vls_warhead_ref,
            ReceiverCallFlags {
                ignore_defenses: false,
                arg6: false,
            },
        );
        commit_hits(
            &[event],
            &mut entities,
            &rules,
            &mut interner,
            &mut houses,
            0,
            None,
        );
    }
    let aircraft_after = entities.health(aircraft_id).unwrap().current();
    assert_eq!(
        aircraft_after, 200,
        "two 200-damage VLS hits at 100% vs light should remove 400 HP"
    );

    for _ in 0..2 {
        detonate_weapon(
            &rules,
            &mut entities,
            &mut interner,
            attacker_id,
            ship_id,
            5,
            5,
            "T055VLS",
        );
    }
    let ship_vls_after = entities.health(ship_id).unwrap().current();
    assert!(
        ship_vls_after <= 475 - 299,
        "two 200-damage VLS hits at 75% vs heavy should remove at least 299 more, got {ship_vls_after}"
    );

    for _ in 0..2 {
        detonate_weapon(
            &rules,
            &mut entities,
            &mut interner,
            attacker_id,
            sub_id,
            20,
            5,
            "T055VLS",
        );
    }
    let sub_after = entities.health(sub_id).unwrap().current();
    assert!(
        sub_after <= 600 - 299,
        "two 200-damage VLS hits at 75% vs heavy should remove at least 299, got {sub_after}"
    );
}

#[test]
fn type055_mod_smoke_vls_spawn_cold_launch_ejection_and_homing() {
    let rules = fixture_rules(true);
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let t055_type = interner.intern("T055");
    let dest_type = interner.intern("DEST");
    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "T055", 10, 10, 600, american_id, t055_type),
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
        .expect("T055 fires a VLS missile at a surface ship");
    assert_eq!(
        spawn.velocity.integer_projection(),
        ProjectileCoord::new(0, 0, 14),
        "a cold-launched T055VLSMissile spawns moving straight up slowly"
    );
    assert_eq!(spawn.speed_leptons_per_frame, 14);
    let guidance = spawn.guidance.expect("ROT > 0 carries guidance");
    assert_eq!(guidance.rot, 20);
    assert_eq!(guidance.course_lock_duration, 15);
    assert_eq!(guidance.acceleration, 2);
    assert_eq!(guidance.cold_launch_frames_remaining, 30);
    assert_eq!(guidance.cold_launch_speed, 14);
    assert_eq!(spawn.guidance.expect("guidance copy").cold_launch_frames_remaining, 30);

    let mut store = crate::sim::projectile::ProjectileStore::new();
    let id = store.spawn(100, spawn.clone());
    let start = store.get(id).unwrap().position();
    let mut target_positions = BTreeMap::new();
    target_positions.insert(target_id, spawn.initial_target_position);
    let dummy = crate::map::resolved_terrain::SharedCellDummy::default();
    for frame in 1..=30u32 {
        store
            .advance(frame, &target_positions, None, &dummy, |_, _| None)
            .detonations
            .is_empty()
            .then_some(())
            .expect("no detonation during cold-launch ejection");
        let projectile = store.get(id).unwrap();
        assert_eq!(projectile.position().x, start.x);
        assert_eq!(projectile.position().y, start.y);
        assert_eq!(projectile.position().z, start.z + frame as i32 * 14);
        assert_eq!(
            projectile.guidance().unwrap().cold_launch_frames_remaining,
            30 - frame as i32
        );
    }
    let mut gained_horizontal = false;
    for frame in 31..=300u32 {
        store.advance(frame, &target_positions, None, &dummy, |_, _| None);
        let step = store.get(id).unwrap().velocity().integer_projection();
        if step.x != 0 || step.y != 0 {
            gained_horizontal = true;
            break;
        }
    }
    assert!(
        gained_horizontal,
        "after ejection the VLS missile homes toward its target"
    );
}

#[test]
fn type055_mod_smoke_vls_launches_from_hull_cell_not_turret() {
    let rules = fixture_rules(true);
    let mut interner = test_interner();
    let american_id = interner.intern("Americans");
    let soviet_id = interner.intern("Soviet");
    let t055_type = interner.intern("T055");
    let dest_type = interner.intern("DEST");
    let mut entities = EntityStore::new();
    let attacker_id = insert_live(
        &mut entities,
        marked_entity(1, "T055", 10, 10, 600, american_id, t055_type),
    );
    let target_id = insert_live(
        &mut entities,
        marked_entity(2, "DEST", 12, 10, 600, soviet_id, dest_type),
    );
    install_entity_attack_target_for_test(&mut entities, attacker_id, target_id);
    align_attackers_to_targets(&mut entities);
    // Keep the hull pointed one way and the 130 mm turret another, so a
    // turret-space VLS origin would land far from the forward deck block.
    let hull = crate::sim::movement::FacingClass::new(0x0000, 0);
    let barrel = crate::sim::movement::FacingClass::new(0x4000, 0);
    *entities.body_facing_mut_for_test(attacker_id).unwrap() = hull;
    entities
        .get_mut(attacker_id)
        .unwrap()
        .barrel_facing = Some(barrel);
    let world = Simulation::new();
    let obj = rules.object("T055").unwrap();
    let source = crate::sim::combat::fire_coord::FireSource::of_entity(
        entities.get(attacker_id).unwrap(),
        hull,
        Some(TargetKind::Entity(target_id)),
    );
    let shot = |hull_space: bool| {
        let mut source = source.clone();
        source.hull_space = hull_space;
        crate::sim::combat::fire_coord::fire_coordinate(
            &entities,
            &interner,
            &world.terrain_objects,
            world.map.resolved_terrain.as_ref(),
            0,
            &rules,
            &source,
            obj,
            1,
            0,
            crate::rules::flh::Flh::default(),
        )
        .coord
    };
    let turret_origin = shot(false);
    let hull_origin = shot(true);
    assert_ne!(turret_origin, hull_origin, "fixture must separate hull from turret space");

    let result = tick(&mut entities, &rules, &mut interner, 0, &mut SimRng::new(7));
    let spawn = result
        .projectile_spawns
        .first()
        .expect("T055 fires a VLS missile at a surface ship");
    assert_eq!(
        spawn.origin, hull_origin,
        "the live T055 VLS shot starts at the hull-fixed cell, not the turret"
    );
}

#[test]
fn type055_mod_smoke_art() {
    let art_ini = IniFile::from_str(MOD_GRAPHICS);
    let art = ArtRegistry::from_ini(&art_ini);
    let entry = art.get("T055").expect("[T055] art section parses");
    assert!(entry.voxel, "Voxel=yes");
    let model = entry.model.as_ref().expect("Model= and ModelSize= parse");
    assert_eq!(model.file, "T055.glb");
    assert_eq!(model.size, 820);
    assert_eq!(model.voxels, None);
    assert_eq!(entry.turret_offset, [164, 0, 0]);
    assert_eq!(entry.effective_turret_offset(false), [164, 0, 0]);
    assert_eq!(entry.cameo_picture.as_deref(), Some("T055ICON.png"));

    let missile = art
        .get("T055VLSArt")
        .expect("[T055VLSArt] art section parses");
    assert!(missile.voxel, "VLS missile Voxel=yes");
    let missile_model = missile.model.as_ref().expect("missile Model= and ModelSize= parse");
    assert_eq!(missile_model.file, "T055VLSMissile.glb");
    assert_eq!(missile_model.size, 144, "missile ModelSize=144");

    let flash = art
        .get("T055VLSFlash")
        .expect("[T055VLSFlash] art section parses");
    let flash_picture = flash.picture.as_ref().expect("flash Picture= parses");
    assert_eq!(flash_picture.file, "T055VLSFlash.png");
    assert_eq!(flash_picture.size, Some([48, 48]));
    assert_eq!(flash.picture_size, Some([48, 48]));
    let flash_config = art
        .anim_runtime_config("T055VLSFlash")
        .expect("flash animation keys parse");
    assert_eq!(
        (
            flash_config.start,
            flash_config.loop_start,
            flash_config.end,
            flash_config.loop_end,
            flash_config.loop_count,
            i32::from(flash_config.rate_logic_frames),
        ),
        (0, 0, 8, 8, 1, 3),
        "8-frame flash, 3 logic ticks per frame (Rate=300)"
    );
    let smoke = art
        .get("T055VLSSmoke")
        .expect("[T055VLSSmoke] art section parses");
    let smoke_picture = smoke.picture.as_ref().expect("smoke Picture= parses");
    assert_eq!(smoke_picture.file, "T055VLSSmoke.png");
    assert_eq!(smoke_picture.size, Some([28, 28]));
    let smoke_config = art
        .anim_runtime_config("T055VLSSmoke")
        .expect("smoke animation keys parse");
    assert_eq!(
        (
            smoke_config.start,
            smoke_config.loop_start,
            smoke_config.end,
            smoke_config.loop_end,
            smoke_config.loop_count,
            i32::from(smoke_config.rate_logic_frames),
        ),
        (0, 0, 6, 6, 1, 5),
        "6-frame trailer puff, 5 logic ticks per frame (Rate=180)"
    );

    // The same fixed art parses alongside the modded rules.
    let rules = fixture_rules(true);
    assert!(rules.object("T055").is_some());
}
