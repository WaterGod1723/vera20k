//! Headless smoke tests for the shipped ASCT Pathfinder Auto-Scout mod data.
//!
//! The tests read the real files under `data/Mods/ASCT` with `include_str!`
//! and `ModDefinition::read`, layer the rules/art additions onto a minimal
//! synthetic stock stub (no retail game data), and verify parsing, all-house
//! prerequisites, the opt-in `AutoScout=` key, art parsing, and the idle Guard
//! auto-scout destination and queue behaviour.

use std::path::Path;

use super::*;
use crate::assets::mod_definition::ModDefinition;
use crate::map::entities::EntityCategory;
use crate::rules::ares_switch::read_ares_way;
use crate::rules::art_data::ArtRegistry;
use crate::rules::ini_parser::IniFile;
use crate::rules::locomotor_type::{LocomotorKind, MovementZone, SpeedType};
use crate::rules::object_type::ObjectCategory;
use crate::rules::ruleset::RuleSet;
use crate::sim::components::NavTargetRef;
use crate::sim::house_state::HouseState;
use crate::sim::intern::InternedId;
use crate::sim::mission::state::MissionTestFixture;
use crate::sim::mission::{MissionDispatchTimer, MissionId, MissionType};
use crate::sim::production::owns_prerequisites;
use crate::sim::vision::FogState;
use crate::sim::vision_fixtures::FogStateFixtures;
use crate::sim::world::{ObjectAiCtx, Simulation};
use crate::util::ini_roots::IniRootConfig;

const MOD_TITLE: &str = "Pathfinder Auto-Scout";
const MOD_DATA: &str = include_str!("../../../../data/Mods/ASCT/asct-rules.ini");
const MOD_ART: &str = include_str!("../../../../data/Mods/ASCT/asct-art.ini");
const RUNTIME_FILES: &[&str] = &[
    "mod.ini",
    "rules.ini",
    "art.ini",
    "asct-rules.ini",
    "asct-art.ini",
    "strings.ini",
    "strings.zh-CN.ini",
    "ASCT.glb",
    "ASCT.mask.png",
    "ASCTICON.png",
];

/// Minimal synthetic stock rules: the three war factories and the scout.
const STOCK_STUB: &str = "\
[General]\n\
FixtureOnly=1\n\
PrerequisitePower=GAPOWR\n\
PrerequisiteFactory=GAWEAP,NAWEAP,YAWEAP\n\
PrerequisiteBarracks=GAPILE\n\
PrerequisiteRadar=GAAIRC\n\
PrerequisiteTech=GATECH\n\
PrerequisiteProc=GAREFN\n\
\n\
[Countries]\n0=Americans\n\
\n\
[VehicleTypes]\n0=ASCT\n\
\n\
[BuildingTypes]\n0=GAWEAP\n1=NAWEAP\n2=YAWEAP\n\
\n\
[Unload]\nRate=.016\n[Move]\nRate=.016\n[Guard]\nRate=.03\n\
\n\
[GAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[NAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[YAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n";

fn fixture_rules_data(stub: &str, data: &str, ares_on: bool) -> RuleSet {
    let _ares = read_ares_way(ares_on);
    let mut ini = IniFile::from_str(stub);
    ini.merge(&IniFile::from_str(data));
    let art = IniFile::from_str(MOD_ART);
    RuleSet::from_ini_with_fixed_art_for_test(&ini, &art).expect("ASCT fixture rules parse")
}

fn fixture_rules_with(stub: &str, ares_on: bool) -> RuleSet {
    fixture_rules_data(stub, MOD_DATA, ares_on)
}

fn fixture_rules(ares_on: bool) -> RuleSet {
    fixture_rules_with(STOCK_STUB, ares_on)
}

fn fixture_rules_without_auto_scout() -> RuleSet {
    let data = MOD_DATA.replace("AutoScout=yes\n", "");
    assert!(!data.contains("AutoScout="));
    fixture_rules_data(STOCK_STUB, &data, true)
}

fn assert_buildable(
    rules: &RuleSet,
    interner: &mut StringInterner,
    buildings: &[&str],
    expected: bool,
) {
    let unit = rules.object("ASCT").expect("ASCT");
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

#[test]
fn asct_mod_smoke_listing() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .map(|base| base.join("data/Mods/ASCT"))
        .find(|candidate| candidate.join("mod.ini").is_file())
        .expect("data/Mods/ASCT/mod.ini exists in the repository");
    let definition = ModDefinition::read(&dir).expect("ASCT mod.ini is readable");
    assert_eq!(definition.name.as_deref(), Some(MOD_TITLE));
    assert_eq!(definition.version.as_deref(), Some("1.0"));
    assert_eq!(definition.author.as_deref(), Some("VERA20K contributors"));
    assert!(
        definition.about.as_deref().is_some_and(|about| {
            let about = about.to_lowercase();
            about.contains("reconnaissance") && about.contains("automatically") && about.contains("shroud")
        }),
        "mod.ini has the auto-scout About line"
    );
    assert_eq!(definition.title("ASCT"), "Pathfinder Auto-Scout 1.0");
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
    assert!(rules_root.contains("2=asct-rules.ini"));
    let art_root = std::fs::read_to_string(dir.join("art.ini")).expect("art.ini readable");
    assert!(art_root.contains("1=artmd.ini"));
    assert!(art_root.contains("2=asct-art.ini"));
    for name in RUNTIME_FILES {
        let text = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
        assert!(!text.contains("T055"), "{name} must not reference Type055");
        assert!(!text.contains("ASMVEH"), "{name} must not reference ASMVEH");
        assert!(!text.contains("RVAN"), "{name} must not reference RVAN");
        assert!(!text.contains("DRILL"), "{name} must not reference DRILL");
    }
}

#[test]
fn asct_mod_smoke_rules() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form(), "Ares fixture reads rules the Ares way");

    let unit = rules.object("ASCT").expect("ASCT is registered");
    assert_eq!(unit.category, ObjectCategory::Vehicle);
    assert_eq!(unit.strength, 180);
    assert!(unit.armor.eq_ignore_ascii_case("light"));
    assert_eq!(unit.cost, 800);
    assert_eq!(unit.soylent, 400);
    assert_eq!(unit.points, 20);
    assert_eq!(unit.tech_level, 4);
    assert_eq!(unit.speed, 9);
    assert_eq!(unit.sight, 8);
    assert!(!unit.naval);
    assert!(!unit.underwater);
    assert!(!unit.harvester);
    assert!(!unit.has_turret, "Turret=no");
    assert_eq!(unit.turret_count, 0);
    assert!(!unit.crusher);
    assert!(!unit.trainable);
    assert!(!unit.bunkerable);
    assert_eq!(unit.threat_posed, 0);
    assert_eq!(unit.size, 3.0);
    assert!(unit.sensors, "Sensors=yes");
    assert_eq!(unit.sensors_sight, 8, "SensorsSight=8");
    assert!(unit.detect_disguise, "DetectDisguise=yes");
    assert_eq!(unit.detect_disguise_range, 8, "DetectDisguiseRange=8");
    assert!(unit.auto_scout, "AutoScout=yes");
    assert!(
        unit.secondary_targets.is_empty(),
        "no SecondaryTargets extension on the unarmed scout"
    );
    assert_eq!(unit.locomotor, LocomotorKind::Drive);
    assert_eq!(unit.speed_type, SpeedType::Wheel);
    assert_eq!(unit.movement_zone, MovementZone::Normal);
    assert_eq!(unit.primary(), None, "unarmed: no primary");
    assert_eq!(unit.secondary(), None, "unarmed: no secondary");
    assert_eq!(unit.elite_primary(), None, "unarmed: no elite primary");
    assert_eq!(
        unit.elite_weapon_list.get(1).and_then(|slot| slot.as_deref()),
        None,
        "unarmed: no elite secondary"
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
            "ASCT Owner includes {country}"
        );
    }

    // The stock reader defaults AutoScout to false when the key is absent,
    // and explicit AutoScout=no is also false.
    for text in [
        "[General]\n[VehicleTypes]\n0=ASCT\n[ASCT]\nStrength=100\n",
        "[General]\n[VehicleTypes]\n0=ASCT\n[ASCT]\nStrength=100\nAutoScout=no\n",
    ] {
        let stock = RuleSet::from_ini(&IniFile::from_str(text)).expect("default fixture parses");
        assert!(
            !stock.object("ASCT").expect("ASCT").auto_scout,
            "AutoScout defaults off"
        );
    }

    // With Ares off, sensor and auto-scout flags still read from the unit.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let stock_unit = stock.object("ASCT").expect("stock ASCT");
    assert!(stock_unit.auto_scout);
    assert!(stock_unit.sensors);
    assert_eq!(stock_unit.sensors_sight, 8);
    assert!(stock_unit.detect_disguise);
    assert_eq!(stock_unit.detect_disguise_range, 8);
    assert_eq!(stock_unit.speed, 9);
    assert_eq!(stock_unit.strength, 180);
}

#[test]
fn asct_mod_smoke_buildable_by_every_side() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form());
    let mut interner = test_interner();
    assert_buildable(&rules, &mut interner, &["GAWEAP"], true);
    assert_buildable(&rules, &mut interner, &["NAWEAP"], true);
    assert_buildable(&rules, &mut interner, &["YAWEAP"], true);
    assert_buildable(&rules, &mut interner, &[], false);

    // With Ares off only stock Prerequisite= (the Allied war factory) applies.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let mut stock_interner = test_interner();
    assert_buildable(&stock, &mut stock_interner, &["GAWEAP"], true);
    assert_buildable(&stock, &mut stock_interner, &["NAWEAP"], false);
    assert_buildable(&stock, &mut stock_interner, &["YAWEAP"], false);
    assert_buildable(&stock, &mut stock_interner, &[], false);
}

#[test]
fn asct_mod_smoke_art() {
    let art_ini = IniFile::from_str(MOD_ART);
    let art = ArtRegistry::from_ini(&art_ini);
    let entry = art.get("ASCT").expect("[ASCT] art section parses");
    assert!(entry.voxel, "Voxel=yes");
    let model = entry.model.as_ref().expect("Model= and ModelSize= parse");
    assert_eq!(model.file, "ASCT.glb");
    assert_eq!(model.size, 210, "ModelSize=210");
    assert_eq!(model.voxels, None);
    assert_eq!(entry.turret_offset, [0, 0, 0], "no TurretOffset");
    assert_eq!(entry.effective_turret_offset(false), [0, 0, 0]);
    assert_eq!(entry.cameo_picture.as_deref(), Some("ASCTICON.png"));

    let rules = fixture_rules(true);
    assert!(rules.object("ASCT").is_some());
}

/// One idle Guard dispatch for a spawned ASCT at (10, 10), with either one
/// shrouded cell or a fully revealed map, and optionally a cleared map byte.
fn dispatch_idle_guard(rules: &RuleSet, shrouded: Option<(u16, u16)>, map_is_clear: bool) -> (Simulation, u64) {
    let mut sim = Simulation::with_seed(11);
    let owner: InternedId = sim.intern("Americans");
    sim.houses.register(HouseState::new(owner, 0, None, false, 0, 10));
    if map_is_clear {
        sim.houses
            .get_mut(&owner)
            .expect("owner house")
            .set_map_is_clear_for_test(true);
    }
    sim.intern_rule_type_ids(rules);
    sim.resolve_type_handles(rules);
    crate::sim::arena_fixture::flat_ground(&mut sim, rules);
    *sim.fog_mut_for_test() = FogState::new(32, 32);
    let revealed: Vec<(u16, u16)> = (0..32)
        .flat_map(|y| (0..32).map(move |x| (x, y)))
        .filter(|cell| Some(*cell) != shrouded)
        .collect();
    sim.fog_mut_for_test()
        .reveal_cells_for_owner(owner, revealed);
    let id = sim
        .spawn_object("ASCT", "Americans", 10, 10, 0, rules)
        .expect("ASCT spawns");
    let now = sim.session.binary_frame();
    sim.substrate
        .entities
        .mission_mut_for_test(id)
        .expect("mission slot")
        .apply_test_fixture(MissionTestFixture {
            current: MissionId::from_known(MissionType::Guard),
            queued: MissionId::NONE,
            suspended: MissionId::NONE,
            movement_bypass_latch: 0,
            handler_state: 0,
            mission_start_frame: now,
            ai_counter: 0,
            dispatch_timer: MissionDispatchTimer::at_frame(now),
        });
    crate::sim::world::dispatch_foot_mission(
        &mut sim,
        id,
        rules,
        &mut ObjectAiCtx::default(),
    )
    .expect("Guard dispatch succeeds");
    (sim, id)
}

#[test]
fn asct_mod_smoke_idle_guard_moves_to_nearest_shrouded_cell() {
    let rules = fixture_rules(true);
    let target = (12, 10);
    let (sim, id) = dispatch_idle_guard(&rules, Some(target), false);
    let mission = sim.substrate.entities.mission(id).expect("mission");
    assert_eq!(
        mission.queued().known(),
        Some(MissionType::Move),
        "idle auto-scout Guard queues Move"
    );
    let entity = sim.substrate.entities.get(id).expect("ASCT entity");
    assert_eq!(
        entity.navigation.nav_com(),
        Some(NavTargetRef::cell(target.0, target.1)),
        "auto-scout picks the nearest shrouded reachable cell"
    );

    // Fully revealed map: nothing shrouded to scout.
    let (clear_sim, clear_id) = dispatch_idle_guard(&rules, None, false);
    let clear_mission = clear_sim
        .substrate
        .entities
        .mission(clear_id)
        .expect("mission");
    assert_eq!(clear_mission.queued().known(), None);
    assert_eq!(
        clear_sim
            .substrate
            .entities
            .get(clear_id)
            .expect("ASCT entity")
            .navigation
            .nav_com(),
        None
    );

    // Cleared map byte: scouting stops even while shroud remains.
    let (done_sim, done_id) = dispatch_idle_guard(&rules, Some(target), true);
    let done_mission = done_sim
        .substrate
        .entities
        .mission(done_id)
        .expect("mission");
    assert_eq!(done_mission.queued().known(), None);
    assert_eq!(
        done_sim
            .substrate
            .entities
            .get(done_id)
            .expect("ASCT entity")
            .navigation
            .nav_com(),
        None
    );

    // Without AutoScout= the same idle Guard keeps stock behaviour.
    let plain_rules = fixture_rules_without_auto_scout();
    let (plain_sim, plain_id) = dispatch_idle_guard(&plain_rules, Some(target), false);
    let plain_mission = plain_sim
        .substrate
        .entities
        .mission(plain_id)
        .expect("mission");
    assert_eq!(plain_mission.queued().known(), None);
    assert_eq!(
        plain_sim
            .substrate
            .entities
            .get(plain_id)
            .expect("ASCT entity")
            .navigation
            .nav_com(),
        None
    );
}
