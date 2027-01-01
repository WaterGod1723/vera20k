# Experimental neural base defense (`NeuralDefense=`)

VERA AI can hand local base defenders to the AWACS defender v13 policy from
`vera20k-ai/awacs-training`. This is a narrow trial, not a replacement for the
commander. It is **off** in the historical profiles and **on** in the selectable
VERA AI profile (`src/rules/vera_ai_adaptive.ini`). Remove `NeuralDefense=yes`
from that file (or set `NeuralDefense=no` in a profile) to turn it off.

## What it controls

- Only while at least one targetable enemy ground/air combat unit is within
  `24` cells of the house's base centre (for the human player post, also of an
  outlying building, combat unit or the `AWACS` itself).
- Own `Vehicle` and `Infantry` fighters within `40` cells of the base centre,
  up to 26, nearest first. A unit already taken over stays attached up to `48`
  cells while the fight lasts, so a short chase past the `40`-cell leash is not
  dropped, but it never follows a fleeing enemy across the map. Units released
  from the roster (or all controlled units when the threat ends) stop their
  old Attack order; units beyond the defend circle are ordered back to the
  base and the rest return to Area Guard. The post's anchor never follows an
  auto-controlled defender chasing an enemy: only buildings, the AWACS,
  manually assigned units, and own fighters within the home leash can anchor
  an outlying defence. Aircraft, ships, docked/deployed units, spies and units
  held by another commander layer are left alone.
- The layer removes this think's native orders for those units and replaces
  them with neural actions: `Attack` a selected enemy, `Move` in one of eight
  compass directions, or hold / walk back inside the `18`-cell defend circle.
  A hold action issues `Guard` (Area Guard) rather than `Stop`, so the unit's
  own auto-acquire keeps firing; a repeated `Attack` on the same target is not
  re-sent every think, so it cannot reset the unit's mission and freeze it.
- The mod stays in control of production, expansion, scouting and the field
  army. Units outside the leash keep their native orders.

## Human player trial: radar as the command post

A human house gets the same neural defense layer while it owns at least one
operational building with `Radar=yes` (for example the stock Airforce Command
Headquarters or Radar Tower), or an operational `AWACS` command helicopter
from the optional AWACS mod. That object is the trial's command post; no new
art or mod is required for the radar route. When both are present the AWACS is
preferred. With the post standing, every 30 frames
(2 seconds) the nearest local defenders are ordered by the model whenever an
enemy enters the `24`-cell warning radius. The anchor is the base centre while
the main base is threatened; otherwise it moves to the nearest own building or
fighter that an enemy is closing on, so attacks on outlying expansions or
forward groups are answered too. Without a radar building, a human house is
never touched. Selling or losing the radar building clears the post's recurrent
state and returns the units to manual control. This player-side path is
compiled into the trial build and does not read the VERA AI profile's
`NeuralDefense=` key; sell or lose the radar to turn it off during a match.

The post's recurrent state, its radar building and the units it currently
controls live in `HouseState::neural_post`, separate from VERA AI's
`CommanderState`, and are saved with the house. While a unit is controlled (and
while the post exists), a pulsing cyan Yuri-style link line is drawn from the
radar command post to every controlled unit, so the player can see exactly
which units the model has taken over. The lines vanish when the threat ends or
the radar/AWACS is sold, lost or destroyed.

### Manual roster

Box-select own infantry/vehicles and left-click the command post (the AWACS
or the radar building) to toggle those units into the neural roster. While the
roster is non-empty, **only** the units on it are taken over, regardless of
their distance from the base; clicking the post again with the same selection
removes them. Removing the last assigned unit returns the post to automatic
mode (nearest local defenders within the leash). Deceased or sold units drop
out of the roster automatically. The toggle is issued as the `NeuralAssign`
command, so it is replayable and kept in saves.

## Model and state

- Weights: 276,105 `f32` values (1,104,420 bytes) embedded from
  `src/sim/vera_commander/neural_defense_weights.bin`, exported from
  `runs/warning_defender_shaped20_v13_secondary15_500k/model.pt`: entity
  transformer (2 layers, `d_model=96`, 4 heads) + GRU (96) + target/direction
  heads. No Python, Torch or ONNX runtime is used in the game.
- Input: the trained 26 friendly / 26 enemy / global observation, schema 1
  with dynamic value features, `value/10`, no coordination columns.
- State: the GRU hidden vector (96 `f32` bit patterns) and target assignment
  rows live in `CommanderState::neural`, so saves, snapshots and state hashing
  include them. Leaving the warning radius clears the state.
- The switch cooldown (3 s, upgrades at 1.5x threat) is enforced in the action
  mask as in training.

## Geometry and feature mapping

| Trained value | VERA value |
| --- | --- |
| warning / target radius `20` | `24` cells |
| defend radius `15` | `18` cells |
| model position `x, y` | cell offset from base centre × `20 / 24` |
| friendly slots | own vehicle/infantry fighters, sorted by entity id |
| enemy slots | seen mobile enemies, top 26 by threat then id, sorted by id |
| types | `aircraft, anti_air, artillery, infantry, tank` buckets |

Type buckets are inferred from `Kind`, air/ground reach, splash and speed; base
value is `cost / 300` clamped to the trained mobile range `1..8`, multiplied by
veterancy (Rookie x1, Veteran x2, Elite x3); threat is the trained per-bucket
base scaled by health. Speed, range and damage are
calibrated from the VERA profile (`Speed/6`, reach in cells, and fire rate per
1000 frames). These are approximations: VERA unit stats are richer than the
toy training unit set, so this is a qualitative trial, not a bit-exact port of
the Python battle.

## Verification

- `neural_defense::tests::matches_pytorch_reference_probe` compares Rust logits,
  argmax, hidden state and value with a PyTorch reference (`< 1e-3`).
- Adapter tests cover slot layout, action masks, switch cooldown and state
  serialization.
- `a_commander_think_takes_over_local_defenders_only_when_switched_on` runs a
  real commander think with `NeuralDefense` off and on, and checks repeatable
  recurrent state.
- The 668 `sim::vera_commander` tests pass with the layer compiled in.

## Attack Command Helicopter (`ATTACK_AWACS`)

The AWACS mod also adds an **Attack Command Helicopter** (`ATTACK_AWACS`),
the offensive counterpart of the `AWACS` command post. A human house that owns
an operational `ATTACK_AWACS` runs the trained attacker v15 cont1 policy every
30 frames (2 seconds) for its local combat units:

- **Attack centre:** with only the attack helicopter selected, click the map
  to designate the attack centre. Select the helicopter and press **Stop**
  (`S`) to cancel the attack: its units return to `Guard` and it stops taking
  them over until a new attack centre is designated or a roster is assigned.
  The default is the helicopter's current
  cell, and the centre is cleared when the helicopter is lost or sold. The
  centre is a player command (`Command::NeuralAttackCenter`) and is saved in
  `HouseState::neural_attack.center`.
- **Roster:** automatic mode takes own mobile units within 40 cells of the
  attack centre (sticky up to 48 cells). Box-select own units and left-click the
  attack helicopter to toggle a manual roster, just like the defense post; a
  non-empty roster takes exactly those units regardless of distance. Both
  post types keep separate rosters and separate recurrent state.
- **Behaviour:** targets in the 24-cell attack radius are attacked with
  `Attack`, direction actions issue a 3-cell `Move`, and `Noop` either advances
  a unit toward the 18-cell ring around the attack centre or holds it on
  `Guard`. When no target is inside the radius, controlled units march to the
  centre ring and hold there. Released units return to `Guard`.
- **Targets:** visible enemy mobile units and structures are both input, with
  structures marked in the structure feature and given zero threat and no
  type one-hot, matching training. Enemy slots are the top 26 by threat then
  id, sorted by id.
- **Model:** 276,393 `f32` values (1,105,572 bytes) embedded from
  `src/sim/vera_commander/neural_attack_weights.bin`, exported from
  `runs/warning_attacker_shaped20_v15_cont1_league_reward_500k/model.pt`.
  It uses schema 2 observations: own 19 features (including value and target
  slot position) and opponent 17 features (including focus count and nearest
  attacker distance), plus the same transformer + GRU + target/direction
  heads. Parity is checked by `neural_attack::tests::matches_pytorch_reference_probe`.
- **Links:** controlled units show the same cyan links as the defense post; an
  amber line joins the helicopter to its designated attack centre.
