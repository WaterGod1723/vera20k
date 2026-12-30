//! AWACS Command Helicopter simulation module (`rules.wasm`).
//!
//! Every second each live AWACS watches a 10-cell command circle:
//!
//! - Friendly combat vehicles inside the circle get a refreshed coordinated
//!   firepower and armour bonus.
//! - Idle (Guard or Area Guard) armed vehicles inside the circle are matched
//!   to visible intruders. Intruders closer to the AWACS are served first;
//!   vehicles are handed out round by round, each to the nearest target,
//!   until every target receives a share sized by its health (one to four
//!   vehicles). A vehicle is only re-ordered when it is not already attacking
//!   its assigned target, so the module never disturbs a manual player order.
//! - The scan is stateless apart from the game's own mission state: it is
//!   deterministic, survives saving and loading, and needs no module
//!   variables.
#![no_std]

use vera20k_sdk::prelude::*;

/// The unit type this module coordinates; keep in sync with awacs-rules.ini.
const AWACS_TYPE: &str = "AWACS";
/// 10 cells, 256 leptons each; keep in sync with Sight= and the tooltip.
const COMMAND_RADIUS_LEPTONS: i32 = 10 * 256;
/// Frames between scans (15 frames is one game second).
const SCAN_EVERY: i32 = 15;
/// Modifier lifetime; three scans so a brief scan gap never drops the buff.
const BUFF_FRAMES: i32 = 45;
const BUFF_FIREPOWER: i64 = fixed(1.12);
const BUFF_ARMOR: i64 = fixed(1.10);
const GROUP_FIREPOWER: i32 = 1;
const GROUP_ARMOR: i32 = 2;

const MAX_AWACS: usize = 16;
const MAX_VEHICLES: usize = 48;
const MAX_TARGETS: usize = 24;
const MAX_VEHICLES_PER_TARGET: usize = 4;

#[derive(Clone, Copy)]
struct Vehicle {
    handle: Techno,
    cell: Cell,
    idle: bool,
    used: bool,
}

impl Vehicle {
    const EMPTY: Self = Self {
        handle: Techno(NO_HANDLE),
        cell: Cell(NO_HANDLE),
        idle: false,
        used: false,
    };
}

#[derive(Clone, Copy)]
struct Target {
    handle: Techno,
    cell: Cell,
    cap: usize,
    assigned: usize,
    distance2: i64,
}

impl Target {
    const EMPTY: Self = Self {
        handle: Techno(NO_HANDLE),
        cell: Cell(NO_HANDLE),
        cap: 0,
        assigned: 0,
        distance2: i64::MAX,
    };
}

/// Read every page of `find` into `out`, returning how many handles were read.
fn collect(mut find: Find, out: &mut [i64]) -> usize {
    let mut total = 0usize;
    let mut after = 0i64;
    let mut page = [NO_HANDLE; 16];
    loop {
        let Ok((count, next)) = find.page(&mut page, after) else {
            break;
        };
        let copy = count.min(out.len() - total);
        out[total..total + copy].copy_from_slice(&page[..copy]);
        total += copy;
        if next == 0 || total == out.len() {
            break;
        }
        after = next;
    }
    total
}

fn distance2(a: Cell, b: Cell) -> i64 {
    let dx = i64::from(a.x()) - i64::from(b.x());
    let dy = i64::from(a.y()) - i64::from(b.y());
    dx * dx + dy * dy
}

fn cell_of(unit: Techno) -> Option<Cell> {
    vera20k_sdk::get(unit, Prop::Cell).ok().map(Cell)
}

/// Whether the vehicle holds a weapon in either slot.
fn is_armed(unit: Techno) -> bool {
    let primary = vera20k_sdk::get(unit, Prop::PrimaryWeapon).unwrap_or(-1);
    let secondary = vera20k_sdk::get(unit, Prop::SecondaryWeapon).unwrap_or(-1);
    primary >= 0 || secondary >= 0
}

/// Whether the vehicle is waiting for orders rather than carrying out a
/// mission the player or another rule gave it.
fn is_idle(unit: Techno) -> bool {
    matches!(
        unit.mission(),
        Ok(mission)
            if mission == Mission::Guard as i64 || mission == Mission::AreaGuard as i64
    )
}

/// Vehicles a target of `health` hit points should occupy: 1 for infantry and
/// light vehicles, up to 4 for super-heavy armour and structures.
fn share_for(health: i64) -> usize {
    if health <= 150 {
        1
    } else if health <= 350 {
        2
    } else if health <= 700 {
        3
    } else {
        MAX_VEHICLES_PER_TARGET
    }
}

fn process_awacs(awacs: Techno) {
    let Ok(house) = awacs.owner() else {
        return;
    };
    let Some(awacs_cell) = cell_of(awacs) else {
        return;
    };

    // Friendly armed vehicles in command range. They are buffed even while
    // busy; only the idle ones are available for new attack missions.
    let mut handles = [NO_HANDLE; MAX_VEHICLES];
    let finder = Find::objects()
        .owned_by(house)
        .near(awacs_cell, COMMAND_RADIUS_LEPTONS)
        .where_prop(Prop::Category, Op::Eq, Category::Vehicle as i64);
    let count = collect(finder, &mut handles);
    let mut vehicles = [Vehicle::EMPTY; MAX_VEHICLES];
    let mut vehicle_count = 0usize;
    for &handle in &handles[..count] {
        if vehicle_count >= MAX_VEHICLES {
            break;
        }
        let unit = Techno(handle);
        if unit == awacs || !is_armed(unit) {
            continue;
        }
        let _ = Modifier::new(
            unit,
            Prop::FirepowerMultiplier,
            ModifierOp::Multiply,
            BUFF_FIREPOWER,
            BUFF_FRAMES,
            awacs.0,
            GROUP_FIREPOWER,
        );
        let _ = Modifier::new(
            unit,
            Prop::ArmorMultiplier,
            ModifierOp::Multiply,
            BUFF_ARMOR,
            BUFF_FRAMES,
            awacs.0,
            GROUP_ARMOR,
        );
        let Some(cell) = cell_of(unit) else {
            continue;
        };
        vehicles[vehicle_count] = Vehicle {
            handle: unit,
            cell,
            idle: is_idle(unit),
            used: false,
        };
        vehicle_count += 1;
    }

    // Visible intruders in command range, nearest to the AWACS first.
    let mut target_handles = [NO_HANDLE; MAX_TARGETS];
    let finder = Find::objects()
        .near(awacs_cell, COMMAND_RADIUS_LEPTONS)
        .where_prop(Prop::Relation, Op::Eq, Relation::Enemy as i64)
        .where_prop(Prop::Visible, Op::Eq, 1)
        .seen_by(house);
    let target_count = collect(finder, &mut target_handles);
    let mut targets = [Target::EMPTY; MAX_TARGETS];
    let mut kept = 0usize;
    for &handle in &target_handles[..target_count] {
        if kept >= MAX_TARGETS {
            break;
        }
        let target = Techno(handle);
        let Ok(health) = target.health() else {
            continue;
        };
        if health <= 0 {
            continue;
        }
        let Some(cell) = cell_of(target) else {
            continue;
        };
        targets[kept] = Target {
            handle: target,
            cell,
            cap: share_for(health).min(MAX_VEHICLES_PER_TARGET),
            assigned: 0,
            distance2: distance2(awacs_cell, cell),
        };
        kept += 1;
    }
    // Insertion sort: highest-priority intruder first; handle breaks ties so
    // every machine makes the same assignment.
    for i in 1..kept {
        let mut j = i;
        while j > 0 {
            let a = targets[j - 1];
            let b = targets[j];
            if (a.distance2, a.handle.0) <= (b.distance2, b.handle.0) {
                break;
            }
            targets.swap(j - 1, j);
            j -= 1;
        }
    }

    // Attackers already on a target count toward its share so the scan does
    // not pile new vehicles onto a target that is already covered.
    for vehicle in &vehicles[..vehicle_count] {
        if vehicle.idle {
            continue;
        }
        let mission = vehicle.handle.mission().ok();
        let current = vehicle.handle.target().ok();
        if mission != Some(Mission::Attack as i64) {
            continue;
        }
        let Some(current) = current else {
            continue;
        };
        for target in targets.iter_mut().take(kept) {
            if target.handle.0 == current {
                target.assigned += 1;
            }
        }
    }

    let has_idle = vehicles[..vehicle_count].iter().any(|vehicle| vehicle.idle);
    if kept == 0 || !has_idle {
        return;
    }

    // Hand out idle vehicles round by round to the highest-priority targets.
    loop {
        let mut assigned_this_round = false;
        let mut remaining = has_idle;
        for target in targets.iter_mut().take(kept) {
            if target.assigned >= target.cap {
                continue;
            }
            let mut best: Option<(usize, i64)> = None;
            for (index, vehicle) in vehicles.iter().enumerate().take(vehicle_count) {
                if !vehicle.idle || vehicle.used {
                    continue;
                }
                let d = distance2(vehicle.cell, target.cell);
                match best {
                    None => best = Some((index, d)),
                    Some((best_index, best_d)) => {
                        let best_handle = vehicles[best_index].handle.0;
                        if d < best_d || (d == best_d && vehicle.handle.0 < best_handle) {
                            best = Some((index, d));
                        }
                    }
                }
            }
            let Some((index, _)) = best else {
                remaining = false;
                break;
            };
            vehicles[index].used = true;
            target.assigned += 1;
            assigned_this_round = true;

            let unit = vehicles[index].handle;
            let on_target = unit.mission().ok() == Some(Mission::Attack as i64)
                && unit.target().ok() == Some(target.handle.0);
            if !on_target {
                let _ = Action::set_mission_on(unit, Mission::Attack, target.handle);
            }
        }
        if !assigned_this_round || !remaining {
            break;
        }
    }
}

fn scan() {
    let Ok(awacs_type) = TypeRef::techno_type(AWACS_TYPE) else {
        return;
    };
    let mut handles = [NO_HANDLE; MAX_AWACS];
    let count = collect(Find::objects().of_type(awacs_type), &mut handles);
    for &handle in &handles[..count] {
        process_awacs(Techno(handle));
    }
}

vera20k_sdk::on_frame!(every = SCAN_EVERY, scan);
