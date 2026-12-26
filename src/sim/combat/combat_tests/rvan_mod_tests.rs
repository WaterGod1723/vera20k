//! Headless smoke tests for the shipped RVAN Rapid Troop Van mod data.
//!
//! The tests read the real files under `data/Mods/RVAN` with `include_str!`
//! and `ModDefinition::read`, layer the rules/art additions onto a minimal
//! synthetic stock stub (no retail game data), and verify parsing,
//! prerequisites, the real spawned transport cargo hold, art and listing.

use std::path::Path;

use super::*;
use crate::assets::mod_definition::ModDefinition;
use crate::map::entities::EntityCategory;
use crate::map::resolved_terrain::test_grid;
use crate::rules::ares_switch::read_ares_way;
use crate::rules::art_data::ArtRegistry;
use crate::rules::ini_parser::IniFile;
use crate::rules::locomotor_type::{LocomotorKind, MovementZone, SpeedType};
use crate::rules::object_type::{ObjectCategory, PipScale};
use crate::rules::ruleset::RuleSet;
use crate::rules::terrain_rules::{LandType, SpeedCostProfile};
use crate::sim::house_state::HouseState;
use crate::sim::passenger::PassengerCargo;
use crate::sim::pathfinding::PathGrid;
use crate::sim::production::owns_prerequisites;
use crate::sim::world::install_fixture_path_grid;
use crate::util::ini_roots::IniRootConfig;

const MOD_TITLE: &str = "Rapid Troop Van";
const MOD_DATA: &str = include_str!("../../../../data/Mods/RVAN/rvan-rules.ini");
const MOD_ART: &str = include_str!("../../../../data/Mods/RVAN/rvan-art.ini");
const RUNTIME_FILES: &[&str] = &[
    "mod.ini",
    "rules.ini",
    "art.ini",
    "rvan-rules.ini",
    "rvan-art.ini",
    "strings.ini",
    "strings.zh-CN.ini",
    "RVAN.glb",
    "RVAN.mask.png",
    "RVANICON.png",
];

/// Minimal synthetic stock rules: the three war factories, one rifle
/// infantryman (Size=1) and a heavy infantryman (Size=2).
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
[InfantryTypes]\n0=E1\n1=E2\n\
\n\
[VehicleTypes]\n0=RVAN\n\
\n\
[BuildingTypes]\n0=GAWEAP\n1=NAWEAP\n2=YAWEAP\n\
\n\
[Unload]\nRate=.016\n[Move]\nRate=.016\n[Guard]\nRate=.03\n\
\n\
[GAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[NAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
[YAWEAP]\nStrength=1000\nArmor=wood\nFactory=UnitType\n\
\n\
[E1]\nStrength=125\nArmor=none\nSpeed=4\nSize=1\n\
Locomotor={4A582744-9839-11d1-B709-00A024DDAFD1}\n\
[E2]\nStrength=200\nArmor=plate\nSpeed=4\nSize=2\n\
Locomotor={4A582744-9839-11d1-B709-00A024DDAFD1}\n";

fn fixture_rules_with(stub: &str, ares_on: bool) -> RuleSet {
    let _ares = read_ares_way(ares_on);
    let mut ini = IniFile::from_str(stub);
    ini.merge(&IniFile::from_str(MOD_DATA));
    let art = IniFile::from_str(MOD_ART);
    RuleSet::from_ini_with_fixed_art_for_test(&ini, &art).expect("RVAN fixture rules parse")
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
    let unit = rules.object("RVAN").expect("RVAN");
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
fn rvan_mod_smoke_listing() {
    // Locate the shipped mod folder from the nearest ancestor that has it,
    // because the test compiles into both the root and nested workspace crates.
    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .map(|base| base.join("data/Mods/RVAN"))
        .find(|candidate| candidate.join("mod.ini").is_file())
        .expect("data/Mods/RVAN/mod.ini exists in the repository");
    let definition = ModDefinition::read(&dir).expect("RVAN mod.ini is readable");
    assert_eq!(definition.name.as_deref(), Some(MOD_TITLE));
    assert_eq!(definition.version.as_deref(), Some("1.0"));
    assert_eq!(definition.author.as_deref(), Some("VERA20K contributors"));
    assert!(
        definition
            .about
            .as_deref()
            .is_some_and(|about| about.contains("10-seat")),
        "mod.ini has the transport About line"
    );
    assert_eq!(definition.title("RVAN"), "Rapid Troop Van 1.0");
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
    assert!(rules_root.contains("2=rvan-rules.ini"));
    let art_root = std::fs::read_to_string(dir.join("art.ini")).expect("art.ini readable");
    assert!(art_root.contains("1=artmd.ini"));
    assert!(art_root.contains("2=rvan-art.ini"));
    // The standalone mod is independent of the Type055 and ASMVEH folders.
    for name in RUNTIME_FILES {
        let text = std::fs::read_to_string(dir.join(name)).unwrap_or_default();
        assert!(!text.contains("T055"), "{name} must not reference Type055");
        assert!(!text.contains("ASMVEH"), "{name} must not reference ASMVEH");
    }
}

#[test]
fn rvan_mod_smoke_rules() {
    let rules = fixture_rules(true);
    assert!(rules.ares_form(), "Ares fixture reads rules the Ares way");

    let unit = rules.object("RVAN").expect("RVAN is registered");
    assert_eq!(unit.category, ObjectCategory::Vehicle);
    assert_eq!(unit.strength, 160);
    assert!(unit.armor.eq_ignore_ascii_case("light"));
    assert_eq!(unit.cost, 700);
    assert_eq!(unit.soylent, 350);
    assert_eq!(unit.points, 25);
    assert_eq!(unit.tech_level, 5);
    assert_eq!(unit.speed, 12);
    assert_eq!(unit.sight, 7);
    assert_eq!(unit.sensors_sight, 0);
    assert!(!unit.naval);
    assert!(!unit.underwater);
    assert!(!unit.harvester);
    assert!(!unit.has_turret, "Turret=no");
    assert_eq!(unit.turret_count, 0);
    assert!(!unit.crusher);
    assert!(!unit.trainable);
    assert_eq!(unit.threat_posed, 0);
    assert_eq!(unit.passengers, 10, "Passengers=10");
    assert_eq!(unit.size_limit, 2.0, "SizeLimit=2");
    assert_eq!(unit.pip_scale, PipScale::Passengers);
    assert!(
        unit.secondary_targets.is_empty(),
        "no SecondaryTargets extension on the unarmed van"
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
            "RVAN Owner includes {country}"
        );
    }

    // Stock (Ares-off) read agrees on the transport data.
    let stock = fixture_rules(false);
    assert!(!stock.ares_form());
    let stock_unit = stock.object("RVAN").expect("stock RVAN");
    assert_eq!(stock_unit.passengers, 10);
    assert_eq!(stock_unit.size_limit, 2.0);
    assert_eq!(stock_unit.speed, 12);
    assert_eq!(stock_unit.strength, 160);
}

#[test]
fn rvan_mod_smoke_buildable_by_every_side() {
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
fn rvan_mod_smoke_ten_seat_capacity() {
    let rules = fixture_rules(true);
    let unit = rules.object("RVAN").expect("RVAN");
    let capacity = unit.passengers;
    let size_limit = unit.size_limit;
    assert_eq!(capacity, 10);

    // The native CargoClass gate admits ten Size=1 infantry and refuses the
    // eleventh; a Size=2 heavy infantryman is admitted but uses two slots.
    let cargo = PassengerCargo::new(capacity as u32, size_limit);
    let mut total = 0;
    for _ in 0..10 {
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
        "eleventh Size=1 infantry must be refused"
    );
    assert!(PassengerCargo::size_fits_transport(0, 2.0, capacity, size_limit));
    assert!(!PassengerCargo::size_fits_transport(total, 2.0, capacity, size_limit));
    assert!(!PassengerCargo::size_fits_transport(0, 3.0, 12, size_limit));

    // Spawn a real RVAN on a clear fixture map and read its installed hold.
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
        .spawn_object("RVAN", "Americans", 10, 10, 0, &rules)
        .expect("RVAN spawns");
    let entity = sim.substrate.entities.get(id).expect("RVAN entity");
    let hold = entity
        .passenger_role()
        .cargo()
        .expect("RVAN spawns with a transport hold");
    assert_eq!(hold.capacity(), 10);
    assert_eq!(hold.size_limit(), 2.0);
    assert_eq!(hold.count(), 0);
    assert!(cargo.can_accept(1.0));
}

#[test]
fn rvan_mod_smoke_art() {
    let art_ini = IniFile::from_str(MOD_ART);
    let art = ArtRegistry::from_ini(&art_ini);
    let entry = art.get("RVAN").expect("[RVAN] art section parses");
    assert!(entry.voxel, "Voxel=yes");
    let model = entry.model.as_ref().expect("Model= and ModelSize= parse");
    assert_eq!(model.file, "RVAN.glb");
    assert_eq!(model.size, 220, "ModelSize=220");
    assert_eq!(model.voxels, None);
    assert_eq!(entry.turret_offset, [0, 0, 0], "no TurretOffset");
    assert_eq!(entry.effective_turret_offset(false), [0, 0, 0]);
    assert_eq!(entry.cameo_picture.as_deref(), Some("RVANICON.png"));

    let rules = fixture_rules(true);
    assert!(rules.object("RVAN").is_some());
}
