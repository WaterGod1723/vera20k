// Copyright (c) 2026 Halvor Nikolai Rusten and VERA20K contributors.
// SPDX-License-Identifier: GPL-3.0-only
// Additional GPLv3 Section 7 terms apply where applicable; see LEGAL.md.

//! Pure-Rust inference for the AWACS attacker v15 cont1 policy.
//!
//! The attacker model uses observation schema v2 (coordination features):
//! own mobile slots are 19-wide, opponent slots 17-wide, the action space is
//! `Noop + attack target + 8 direction moves`. It is hosted by the
//! `ATTACK_AWACS` Attack Command Helicopter and can be aimed at a
//! player-designated attack centre.

use std::sync::OnceLock;

use crate::rules::mission_data::MissionType;
use crate::rules::ruleset::RuleSet;
use crate::sim::combat::veterancy::VeterancyRank;
use crate::sim::command::Command;
use crate::sim::commander_state::NeuralAttackState;
use crate::sim::intern::InternedId;
use crate::sim::world::{FrameEffects, Simulation};

use super::army::Orders;
use super::model::{self, Kind, Profile, Profiles};
use super::neural_defense::{
    Bucket, D, DEFEND_CELLS, DIRECTION_STEP_CELLS, E, F, LEASH_CELLS, LOGIC_FPS, NACT,
    NEG_INF, NDIR, STICKY_LEASH_CELLS, SWITCH_FRAMES, T, TRAINED_MATCH_SECONDS,
    UPGRADE_THRESHOLD, WARNING_CELLS, can_attack, cell_distance, clamp_cell, classify,
    model_pos, model_speed, model_value, shot_damage,
};
use super::view::{Own, Seen, View};

const DF: usize = 19;
const DE: usize = 17;
const DG: usize = 8;
const HD: usize = 24;
const HEADS: usize = 4;
const FF: usize = 192;
const LAYERS: usize = 2;

static WEIGHT_BYTES: &[u8] = include_bytes!("neural_attack_weights.bin");
static MODEL: OnceLock<Model> = OnceLock::new();

struct Layer {
    norm1_w: &'static [f32],
    norm1_b: &'static [f32],
    in_w: &'static [f32],
    in_b: &'static [f32],
    out_w: &'static [f32],
    out_b: &'static [f32],
    norm2_w: &'static [f32],
    norm2_b: &'static [f32],
    lin1_w: &'static [f32],
    lin1_b: &'static [f32],
    lin2_w: &'static [f32],
    lin2_b: &'static [f32],
}

struct Model {
    f_w1: &'static [f32],
    f_b1: &'static [f32],
    f_w2: &'static [f32],
    f_b2: &'static [f32],
    e_w1: &'static [f32],
    e_b1: &'static [f32],
    e_w2: &'static [f32],
    e_b2: &'static [f32],
    g_w1: &'static [f32],
    g_b1: &'static [f32],
    g_w2: &'static [f32],
    g_b2: &'static [f32],
    token_type: &'static [f32],
    layers: [Layer; LAYERS],
    q_w: &'static [f32],
    q_b: &'static [f32],
    k_w: &'static [f32],
    k_b: &'static [f32],
    noop_head: &'static [f32],
    dir_w: &'static [f32],
    dir_b: &'static [f32],
    value_w1: &'static [f32],
    value_b1: &'static [f32],
    value_w2: &'static [f32],
    value_b2: &'static [f32],
    mem_wih: &'static [f32],
    mem_whh: &'static [f32],
    mem_bih: &'static [f32],
    mem_bhh: &'static [f32],
    mem_proj_w: &'static [f32],
    mem_proj_b: &'static [f32],
}

impl Model {
    fn load() -> &'static Self {
        MODEL.get_or_init(|| {
            let raw: Vec<f32> = WEIGHT_BYTES
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(
                raw.len(),
                276_393,
                "unexpected neural_attack_weights.bin size"
            );
            let w: &'static [f32] = Vec::leak(raw);
            let mut p = 0usize;
            let mut take = |n: usize| -> &'static [f32] {
                let start = p;
                p += n;
                &w[start..p]
            };
            let layer = |take: &mut dyn FnMut(usize) -> &'static [f32]| Layer {
                norm1_w: take(D),
                norm1_b: take(D),
                in_w: take(3 * D * D),
                in_b: take(3 * D),
                out_w: take(D * D),
                out_b: take(D),
                norm2_w: take(D),
                norm2_b: take(D),
                lin1_w: take(FF * D),
                lin1_b: take(FF),
                lin2_w: take(D * FF),
                lin2_b: take(D),
            };
            let m = Model {
                f_w1: take(D * DF),
                f_b1: take(D),
                f_w2: take(D * D),
                f_b2: take(D),
                e_w1: take(D * DE),
                e_b1: take(D),
                e_w2: take(D * D),
                e_b2: take(D),
                g_w1: take(D * DG),
                g_b1: take(D),
                g_w2: take(D * D),
                g_b2: take(D),
                token_type: take(3 * D),
                layers: [layer(&mut take), layer(&mut take)],
                q_w: take(D * D),
                q_b: take(D),
                k_w: take(D * D),
                k_b: take(D),
                noop_head: take(D),
                dir_w: take(NDIR * D),
                dir_b: take(NDIR),
                value_w1: take(D * D),
                value_b1: take(D),
                value_w2: take(D),
                value_b2: take(1),
                mem_wih: take(3 * D * D),
                mem_whh: take(3 * D * D),
                mem_bih: take(3 * D),
                mem_bhh: take(3 * D),
                mem_proj_w: take(D * D),
                mem_proj_b: take(D),
            };
            assert_eq!(p, w.len(), "neural_attack weight layout mismatch");
            m
        })
    }
}

fn gelu(x: f32) -> f32 {
    let z = x * 0.707_106_77;
    let sign = if z < 0.0 { -1.0 } else { 1.0 };
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-a * a).exp();
    0.5 * x * (1.0 + sign * y)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn linear(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    let in_dim = x.len();
    for (o, slot) in out.iter_mut().enumerate() {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut sum = b[o];
        for i in 0..in_dim {
            sum += row[i] * x[i];
        }
        *slot = sum;
    }
}

fn linear_gelu(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    linear(x, w, b, out);
    for v in out.iter_mut() {
        *v = gelu(*v);
    }
}

fn layer_norm(x: &[f32], w: &[f32], b: &[f32], out: &mut [f32]) {
    let n = x.len();
    let mean = x.iter().sum::<f32>() / n as f32;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
    let inv = 1.0 / (var + 1.0e-5).sqrt();
    for i in 0..n {
        out[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

fn attention_layer(layer: &Layer, tokens: &mut [f32], token_mask: &[bool]) {
    let mut normed = vec![0.0f32; T * D];
    for t in 0..T {
        layer_norm(
            &tokens[t * D..(t + 1) * D],
            layer.norm1_w,
            layer.norm1_b,
            &mut normed[t * D..(t + 1) * D],
        );
    }
    let mut qkv = vec![0.0f32; T * 3 * D];
    for t in 0..T {
        let n = &normed[t * D..(t + 1) * D];
        let mut q = [0.0f32; D];
        let mut k = [0.0f32; D];
        let mut v = [0.0f32; D];
        linear(n, &layer.in_w[0..D * D], &layer.in_b[0..D], &mut q);
        linear(
            n,
            &layer.in_w[D * D..2 * D * D],
            &layer.in_b[D..2 * D],
            &mut k,
        );
        linear(
            n,
            &layer.in_w[2 * D * D..3 * D * D],
            &layer.in_b[2 * D..3 * D],
            &mut v,
        );
        qkv[t * 3 * D..t * 3 * D + D].copy_from_slice(&q);
        qkv[t * 3 * D + D..t * 3 * D + 2 * D].copy_from_slice(&k);
        qkv[t * 3 * D + 2 * D..t * 3 * D + 3 * D].copy_from_slice(&v);
    }
    let scale = 1.0 / (HD as f32).sqrt();
    let mut ctx = vec![0.0f32; T * D];
    for head in 0..HEADS {
        let hoff = head * HD;
        for i in 0..T {
            let qi = &qkv[i * 3 * D + hoff..i * 3 * D + hoff + HD];
            let mut scores = [f32::NEG_INFINITY; T];
            let mut max_score = f32::NEG_INFINITY;
            for j in 0..T {
                if !token_mask[j] {
                    continue;
                }
                let kj = &qkv[j * 3 * D + D + hoff..j * 3 * D + D + hoff + HD];
                let mut s = 0.0f32;
                for d in 0..HD {
                    s += qi[d] * kj[d];
                }
                s *= scale;
                scores[j] = s;
                if s > max_score {
                    max_score = s;
                }
            }
            let mut denom = 0.0f32;
            for j in 0..T {
                if token_mask[j] {
                    scores[j] = (scores[j] - max_score).exp();
                    denom += scores[j];
                }
            }
            if denom > 0.0 {
                let inv = 1.0 / denom;
                for d in 0..HD {
                    let mut acc = 0.0f32;
                    for j in 0..T {
                        if token_mask[j] {
                            let vj =
                                &qkv[j * 3 * D + 2 * D + hoff..j * 3 * D + 2 * D + hoff + HD];
                            acc += scores[j] * inv * vj[d];
                        }
                    }
                    ctx[i * D + hoff + d] = acc;
                }
            }
        }
    }
    let mut proj = [0.0f32; D];
    for t in 0..T {
        linear(
            &ctx[t * D..(t + 1) * D],
            layer.out_w,
            layer.out_b,
            &mut proj,
        );
        for d in 0..D {
            tokens[t * D + d] += proj[d];
        }
    }
    let mut n2 = [0.0f32; D];
    let mut h1 = [0.0f32; FF];
    let mut h2 = [0.0f32; D];
    for t in 0..T {
        layer_norm(
            &tokens[t * D..(t + 1) * D],
            layer.norm2_w,
            layer.norm2_b,
            &mut n2,
        );
        linear_gelu(&n2, layer.lin1_w, layer.lin1_b, &mut h1);
        linear(&h1, layer.lin2_w, layer.lin2_b, &mut h2);
        for d in 0..D {
            tokens[t * D + d] += h2[d];
        }
    }
}

fn project_token(
    x: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2: &[f32],
    b2: &[f32],
    token_bias: &[f32],
    out: &mut [f32],
) {
    let mut h = [0.0f32; D];
    linear_gelu(x, w1, b1, &mut h);
    linear(&h, w2, b2, out);
    for d in 0..D {
        out[d] += token_bias[d];
    }
}

pub(crate) struct NeuralOutput {
    pub actions: [usize; F],
    #[allow(dead_code, reason = "checked against the PyTorch reference probe in tests")]
    pub logits: Vec<f32>,
    #[allow(dead_code, reason = "checked against the PyTorch reference probe in tests")]
    pub value: f32,
    pub hidden: [f32; D],
}

/// One deterministic attacker decision for the 26 own / 26 opponent slots.
pub(crate) fn forward(
    friendly: &[f32],
    enemy: &[f32],
    friendly_mask: &[bool],
    enemy_mask: &[bool],
    global: &[f32],
    action_mask: &[bool],
    hidden: &[f32; D],
) -> NeuralOutput {
    let m = Model::load();
    assert_eq!(friendly.len(), F * DF);
    assert_eq!(enemy.len(), E * DE);
    assert_eq!(friendly_mask.len(), F);
    assert_eq!(enemy_mask.len(), E);
    assert_eq!(global.len(), DG);
    assert_eq!(action_mask.len(), F * NACT);

    let mut token_mask = [false; T];
    token_mask[..F].copy_from_slice(friendly_mask);
    token_mask[F..F + E].copy_from_slice(enemy_mask);
    token_mask[T - 1] = true;

    let mut tokens = vec![0.0f32; T * D];
    let token_type = m.token_type;
    for i in 0..F {
        project_token(
            &friendly[i * DF..(i + 1) * DF],
            m.f_w1,
            m.f_b1,
            m.f_w2,
            m.f_b2,
            &token_type[0..D],
            &mut tokens[i * D..(i + 1) * D],
        );
    }
    for j in 0..E {
        project_token(
            &enemy[j * DE..(j + 1) * DE],
            m.e_w1,
            m.e_b1,
            m.e_w2,
            m.e_b2,
            &token_type[D..2 * D],
            &mut tokens[(F + j) * D..(F + j + 1) * D],
        );
    }
    project_token(
        global,
        m.g_w1,
        m.g_b1,
        m.g_w2,
        m.g_b2,
        &token_type[2 * D..3 * D],
        &mut tokens[(T - 1) * D..T * D],
    );

    for layer in &m.layers {
        attention_layer(layer, &mut tokens, &token_mask);
    }

    let mut pooled = [0.0f32; D];
    let mut count = 0usize;
    for t in 0..T {
        if token_mask[t] {
            for d in 0..D {
                pooled[d] += tokens[t * D + d];
            }
            count += 1;
        }
    }
    let inv_count = 1.0 / (count.max(1) as f32);
    for v in pooled.iter_mut() {
        *v *= inv_count;
    }

    let mut hidden_out = [0.0f32; D];
    let mut gi = [0.0f32; 3 * D];
    let mut gh = [0.0f32; 3 * D];
    linear(&pooled, m.mem_wih, m.mem_bih, &mut gi);
    linear(hidden, m.mem_whh, m.mem_bhh, &mut gh);
    for d in 0..D {
        let r = sigmoid(gi[d] + gh[d]);
        let z = sigmoid(gi[D + d] + gh[D + d]);
        let n = (gi[2 * D + d] + r * gh[2 * D + d]).tanh();
        hidden_out[d] = (1.0 - z) * n + z * hidden[d];
    }
    let mut mem = [0.0f32; D];
    linear(&hidden_out, m.mem_proj_w, m.mem_proj_b, &mut mem);
    for t in 0..T {
        for d in 0..D {
            tokens[t * D + d] += mem[d];
        }
    }
    for d in 0..D {
        pooled[d] += mem[d];
    }

    let mut q_all = vec![0.0f32; F * D];
    let mut k_all = vec![0.0f32; E * D];
    for i in 0..F {
        linear(
            &tokens[i * D..(i + 1) * D],
            m.q_w,
            m.q_b,
            &mut q_all[i * D..(i + 1) * D],
        );
    }
    for j in 0..E {
        let t = F + j;
        linear(
            &tokens[t * D..(t + 1) * D],
            m.k_w,
            m.k_b,
            &mut k_all[j * D..(j + 1) * D],
        );
    }

    let head_scale = 1.0 / (D as f32).sqrt();
    let mut logits = vec![0.0f32; F * NACT];
    let mut actions = [0usize; F];
    for i in 0..F {
        let q = &q_all[i * D..(i + 1) * D];
        let mut row = [0.0f32; NACT];
        let mut s = 0.0f32;
        for d in 0..D {
            s += q[d] * m.noop_head[d];
        }
        row[0] = s * head_scale;
        for j in 0..E {
            let k = &k_all[j * D..(j + 1) * D];
            let mut dot = 0.0f32;
            for d in 0..D {
                dot += q[d] * k[d];
            }
            row[1 + j] = dot * head_scale;
        }
        for a in 0..NDIR {
            let mut dir = m.dir_b[a];
            let w = &m.dir_w[a * D..(a + 1) * D];
            for d in 0..D {
                dir += w[d] * q[d];
            }
            row[1 + E + a] = dir;
        }
        let mut best = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for c in 0..NACT {
            let v = if action_mask[i * NACT + c] {
                row[c]
            } else {
                NEG_INF
            };
            logits[i * NACT + c] = v;
            if v > best_val {
                best_val = v;
                best = c;
            }
        }
        actions[i] = best;
    }

    let mut vh = [0.0f32; D];
    linear_gelu(&pooled, m.value_w1, m.value_b1, &mut vh);
    let mut value = m.value_b2[0];
    for d in 0..D {
        value += m.value_w2[d] * vh[d];
    }

    NeuralOutput {
        actions,
        logits,
        value,
        hidden: hidden_out,
    }
}

// ---------------------------------------------------------------------------
// VERA battlefield adapter (experimental `ATTACK_AWACS` layer)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub(crate) struct AttackTarget {
    pub id: u64,
    pub cell: (u16, u16),
    pub hp_ratio: f32,
    pub speed: f32,
    pub range: f32,
    pub damage: f32,
    pub threat: f32,
    pub in_zone: bool,
    pub structure: bool,
    pub air: bool,
    pub bucket: Bucket,
    pub value: f32,
}

impl AttackTarget {
    fn from_seen(
        seen: &Seen,
        profile: &Profile,
        center: (u16, u16),
        rank: VeterancyRank,
    ) -> Self {
        let bucket = classify(seen.kind, profile);
        let structure = profile.kind.building();
        let max_hp = profile.hp.max(1) as f32;
        let hp_ratio = (seen.hp as f32 / max_hp).clamp(0.0, 1.0);
        let range = profile
            .ground_range
            .max(profile.air_range)
            .max(profile.range)
            .max(0) as f32;
        let air = seen.kind == Kind::Air;
        let in_zone = cell_distance(seen.cell, center) <= WARNING_CELLS + 1.0e-4;
        let threat = if structure {
            0.0
        } else {
            bucket.base_threat() * (0.5 + 0.5 * hp_ratio)
        };
        Self {
            id: seen.id,
            cell: seen.cell,
            hp_ratio,
            speed: model_speed(profile),
            range,
            damage: shot_damage(profile),
            threat,
            in_zone,
            structure,
            air,
            bucket,
            value: model_value(profile, rank),
        }
    }
}

pub(crate) struct EncodedAttack {
    pub own: Vec<f32>,
    pub opp: Vec<f32>,
    pub own_mask: Vec<bool>,
    pub opp_mask: Vec<bool>,
    pub global: [f32; DG],
    pub action_mask: Vec<bool>,
}

/// Encode the trained attacker v15 cont1 observation (schema 2, coordination
/// features, dynamic value) from VERA units around `center`.
pub(crate) fn build_observation(
    frame: u32,
    center: (u16, u16),
    own: &[super::neural_defense::FriendlyUnit],
    targets: &[AttackTarget],
    target_total: usize,
) -> EncodedAttack {
    assert!(own.len() <= F);
    assert!(targets.len() <= E);
    let pos_scale = 45.0f32;
    let speed_scale = 3.0f32;
    let range_scale = 10.0f32;
    let damage_scale = 30.0f32;
    let threat_scale = 5.0f32;
    let value_scale = 10.0f32;
    let switch_seconds = SWITCH_FRAMES as f32 / LOGIC_FPS;

    let mut target_slot = std::collections::BTreeMap::new();
    for (j, target) in targets.iter().enumerate() {
        target_slot.insert(target.id, j);
    }

    let mut own_feat = vec![0.0f32; F * DF];
    let mut own_mask = vec![false; F];
    let mut action_mask = vec![false; F * NACT];
    for (i, unit) in own.iter().enumerate() {
        own_mask[i] = true;
        let (mx, my) = model_pos(unit.cell, center);
        let inside = cell_distance(unit.cell, center) <= WARNING_CELLS + 1.0e-4;
        let current_slot = unit.target_id.and_then(|id| target_slot.get(&id).copied());
        let (moving, attacking) = if unit.mission_moving {
            (1.0, 0.0)
        } else if let Some(j) = current_slot {
            if cell_distance(unit.cell, targets[j].cell) <= unit.range + 1.0e-4 {
                (0.0, 1.0)
            } else {
                (1.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };
        let switch_ready = unit.assigned_frame.map_or(1.0, |since| {
            ((frame.saturating_sub(since) as f32 / LOGIC_FPS) / switch_seconds).min(1.0)
        });
        let feat = &mut own_feat[i * DF..(i + 1) * DF];
        feat[0] = mx / pos_scale;
        feat[1] = my / pos_scale;
        feat[2] = unit.hp_ratio;
        feat[3] = unit.speed / speed_scale;
        feat[4] = unit.range / range_scale;
        feat[5] = unit.damage / damage_scale;
        feat[6] = unit.cooldown_remaining;
        feat[7] = if inside { 1.0 } else { 0.0 };
        feat[8] = if unit.target_id.is_some() { 1.0 } else { 0.0 };
        feat[9] = switch_ready;
        feat[10] = moving;
        feat[11] = attacking;
        feat[12 + unit.bucket.index()] = 1.0;
        feat[17] = unit.value / value_scale;
        feat[18] = current_slot.map_or(0.0, |j| (j as f32 + 1.0) / (E as f32 + 1.0));

        action_mask[i * NACT] = true;
        let current_legal = current_slot.is_some_and(|j| {
            let target = &targets[j];
            target.in_zone && can_attack(unit.bucket, target.air)
        });
        let cooldown_active = unit.target_id.is_some()
            && unit
                .assigned_frame
                .is_some_and(|since| frame < since.saturating_add(SWITCH_FRAMES));
        for (j, target) in targets.iter().enumerate() {
            if !target.in_zone || !can_attack(unit.bucket, target.air) {
                continue;
            }
            let mut legal = true;
            if cooldown_active && current_slot != Some(j) {
                let upgrade_ok = current_slot.is_some_and(|prev| {
                    target.threat >= targets[prev].threat * UPGRADE_THRESHOLD - 1.0e-6
                });
                if current_legal && !upgrade_ok {
                    legal = false;
                }
            }
            action_mask[i * NACT + 1 + j] = legal;
        }
        for a in 0..NDIR {
            action_mask[i * NACT + 1 + E + a] = true;
        }
    }

    let mut opp_feat = vec![0.0f32; E * DE];
    let mut opp_mask = vec![false; E];
    for (j, target) in targets.iter().enumerate() {
        opp_mask[j] = true;
        let (mx, my) = model_pos(target.cell, center);
        let focus = own
            .iter()
            .filter(|unit| unit.target_id == Some(target.id))
            .count() as f32;
        let nearest = own
            .iter()
            .map(|unit| cell_distance(unit.cell, target.cell))
            .fold(f32::INFINITY, f32::min);
        let nearest = if nearest.is_finite() {
            (nearest / WARNING_CELLS).min(1.0)
        } else {
            1.0
        };
        let feat = &mut opp_feat[j * DE..(j + 1) * DE];
        feat[0] = mx / pos_scale;
        feat[1] = my / pos_scale;
        feat[2] = target.hp_ratio;
        feat[3] = target.speed / speed_scale;
        feat[4] = target.range / range_scale;
        feat[5] = target.damage / damage_scale;
        feat[6] = target.threat / threat_scale;
        feat[7] = if target.structure { 1.0 } else { 0.0 };
        feat[8] = if target.in_zone { 1.0 } else { 0.0 };
        if !target.structure {
            feat[9 + target.bucket.index()] = 1.0;
        }
        feat[14] = target.value / value_scale;
        feat[15] = (focus / 4.0).min(1.0);
        feat[16] = nearest;
    }

    let own_alive = own.len() as f32;
    let opp_count = target_total as f32;
    let high_threat = targets.iter().any(|target| target.threat >= 4.0);
    let global = [
        (frame as f32 / LOGIC_FPS / TRAINED_MATCH_SECONDS).clamp(0.0, 1.0),
        20.0 / pos_scale,
        15.0 / pos_scale,
        1.0,
        own_alive / F as f32,
        (opp_count / E as f32).min(1.0),
        if high_threat { 1.0 } else { 0.0 },
        1.0,
    ];

    EncodedAttack {
        own: own_feat,
        opp: opp_feat,
        own_mask,
        opp_mask,
        global,
        action_mask,
    }
}

fn controls_attack_unit(kind: Kind) -> bool {
    matches!(kind, Kind::Infantry | Kind::Vehicle | Kind::Air)
}

fn push_hold_or_advance(
    unit: &Own,
    center: (u16, u16),
    map_size: (u16, u16),
    commands: &mut Vec<Command>,
) {
    if cell_distance(unit.cell, center) > DEFEND_CELLS + 1.0e-4 {
        let dx = f32::from(unit.cell.0) - f32::from(center.0);
        let dy = f32::from(unit.cell.1) - f32::from(center.1);
        let dist = (dx * dx + dy * dy).sqrt().max(1.0e-6);
        let dest = clamp_cell(
            f32::from(center.0) + dx / dist * DEFEND_CELLS,
            f32::from(center.1) + dy / dist * DEFEND_CELLS,
            map_size,
        );
        commands.push(Command::Move {
            entity_id: unit.id,
            target_rx: dest.0,
            target_ry: dest.1,
        });
    } else if !matches!(
        unit.mission,
        Some(MissionType::Guard | MissionType::AreaGuard)
    ) {
        commands.push(Command::Guard {
            entity_id: unit.id,
            target: None,
        });
    }
}

fn push_release_orders(
    view: &View,
    previous: &std::collections::BTreeSet<u64>,
    keep: &std::collections::BTreeSet<u64>,
    commands: &mut Vec<Command>,
) {
    for unit in &view.own {
        if !previous.contains(&unit.id) || keep.contains(&unit.id) {
            continue;
        }
        if unit.hp == 0
            || unit.docked
            || unit.deployed
            || unit.deploy_transitioning
            || unit.invulnerable
            || !controls_attack_unit(unit.kind)
        {
            continue;
        }
        if !matches!(
            unit.mission,
            Some(MissionType::Guard | MissionType::AreaGuard)
        ) {
            commands.push(Command::Guard {
                entity_id: unit.id,
                target: None,
            });
        }
    }
}

/// Run one neural attack decision around `center`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn apply(
    sim: &Simulation,
    view: &View,
    profiles: &Profiles,
    center: (u16, u16),
    state: &mut NeuralAttackState,
    orders: &mut Orders<'_>,
    log: &mut Vec<String>,
) -> bool {
    let frame = view.frame;
    let previous: std::collections::BTreeMap<u64, (u64, u32)> = state
        .targets
        .iter()
        .map(|&(unit, target, frame)| (unit, (target, frame)))
        .collect();
    let previous_controlled: std::collections::BTreeSet<u64> =
        state.controlled.iter().copied().collect();
    let manual: std::collections::BTreeSet<u64> = state.manual.iter().copied().collect();
    let manual_mode = !manual.is_empty();

    if state.suspended {
        let mut released = Vec::new();
        if state.post.is_some() {
            let keep = std::collections::BTreeSet::new();
            push_release_orders(view, &previous_controlled, &keep, &mut released);
        }
        state.hidden.clear();
        state.targets.clear();
        state.controlled.clear();
        if !released.is_empty() {
            orders.push_neural(released);
        }
        return false;
    }

    let mut friendlies: Vec<(i32, super::neural_defense::FriendlyUnit)> = view
        .army()
        .filter(|unit| {
            controls_attack_unit(unit.kind)
                && !unit.docked
                && !unit.deployed
                && !unit.deploy_transitioning
                && !unit.invulnerable
                && !orders.held(unit.id)
                && state.post != Some(unit.id)
                && sim.interner().resolve(unit.type_id) != "ATTACK_AWACS"
                && sim.interner().resolve(unit.type_id) != "AWACS"
                && if manual_mode {
                    manual.contains(&unit.id)
                } else {
                    model::distance_sq(unit.cell, center) <= (LEASH_CELLS as i32).pow(2)
                        || (previous_controlled.contains(&unit.id)
                            && model::distance_sq(unit.cell, center)
                                <= (STICKY_LEASH_CELLS as i32).pow(2))
                }
        })
        .filter_map(|unit| {
            let profile = profiles.get(unit.type_id)?;
            let key = if manual_mode || previous_controlled.contains(&unit.id) {
                0
            } else {
                model::distance_sq(unit.cell, center)
            };
            let rank = sim
                .entities()
                .get(unit.id)
                .map_or(VeterancyRank::Rookie, |e| e.veterancy.rank_kind());
            Some((
                key,
                super::neural_defense::FriendlyUnit::from_own(
                    unit,
                    profile,
                    previous.get(&unit.id).copied(),
                    rank,
                ),
            ))
        })
        .collect();
    friendlies.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));
    friendlies.truncate(F);
    friendlies.sort_by_key(|(_, unit)| unit.id);
    let friendlies: Vec<super::neural_defense::FriendlyUnit> =
        friendlies.into_iter().map(|(_, unit)| unit).collect();

    if friendlies.is_empty() {
        let mut released = Vec::new();
        if state.post.is_some() {
            let keep = std::collections::BTreeSet::new();
            push_release_orders(view, &previous_controlled, &keep, &mut released);
            if !released.is_empty() {
                orders.push_neural(released);
            }
        }
        state.hidden.clear();
        state.targets.clear();
        state.controlled.clear();
        return false;
    }

    let mut targets: Vec<AttackTarget> = view
        .seen
        .iter()
        .filter(|seen| {
            seen.hp > 0
                && !seen.invulnerable
                && !matches!(seen.kind, Kind::Other | Kind::Naval)
        })
        .filter_map(|seen| {
            let profile = profiles.get(seen.type_id)?;
            let rank = sim
                .entities()
                .get(seen.id)
                .map_or(VeterancyRank::Rookie, |e| e.veterancy.rank_kind());
            Some(AttackTarget::from_seen(seen, profile, center, rank))
        })
        .collect();
    let target_total = targets.len();
    targets.sort_by(|a, b| b.threat.total_cmp(&a.threat).then_with(|| a.id.cmp(&b.id)));
    targets.truncate(E);
    targets.sort_by_key(|target| target.id);

    let controlled: std::collections::BTreeSet<u64> =
        friendlies.iter().map(|unit| unit.id).collect();
    orders.drop_commands_for_units(&controlled);
    let mut commands = Vec::new();
    if state.post.is_some() {
        push_release_orders(view, &previous_controlled, &controlled, &mut commands);
    }

    let has_target_in_zone = targets.iter().any(|target| target.in_zone);
    if !has_target_in_zone {
        // No enemy in the attack radius: march to the attack centre and hold
        // there until something enters the zone.
        state.hidden.clear();
        state.targets.clear();
        for unit in &friendlies {
            if let Some(own) = view.own.iter().find(|own| own.id == unit.id) {
                push_hold_or_advance(own, center, view.map_size, &mut commands);
            }
        }
        orders.push_neural(commands);
        state.controlled = controlled.into_iter().collect();
        return true;
    }

    let first_decision = state.hidden.len() != D;
    let mut hidden = [0.0f32; D];
    if !first_decision {
        for (slot, bits) in hidden.iter_mut().zip(state.hidden.iter()) {
            *slot = f32::from_bits(*bits);
        }
    }
    let encoded = build_observation(frame, center, &friendlies, &targets, target_total);
    let out = forward(
        &encoded.own,
        &encoded.opp,
        &encoded.own_mask,
        &encoded.opp_mask,
        &encoded.global,
        &encoded.action_mask,
        &hidden,
    );

    let mut next_targets = Vec::new();
    for (i, unit) in friendlies.iter().enumerate() {
        let action = out.actions[i];
        if action == 0 {
            if let Some(own) = view.own.iter().find(|own| own.id == unit.id) {
                push_hold_or_advance(own, center, view.map_size, &mut commands);
            }
        } else if action <= targets.len() {
            let target = &targets[action - 1];
            let same_target = previous
                .get(&unit.id)
                .is_some_and(|&(previous_target, _)| previous_target == target.id);
            if !(same_target && unit.mission == Some(MissionType::Attack)) {
                commands.push(Command::Attack {
                    attacker_id: unit.id,
                    target_id: target.id,
                });
            }
            let since = match previous.get(&unit.id) {
                Some(&(previous_target, since)) if previous_target == target.id => since,
                _ => frame,
            };
            next_targets.push((unit.id, target.id, since));
        } else {
            let direction = action - 1 - E;
            let angle = direction as f32 * std::f32::consts::FRAC_PI_4;
            let dest = clamp_cell(
                f32::from(unit.cell.0) + angle.cos() * DIRECTION_STEP_CELLS,
                f32::from(unit.cell.1) + angle.sin() * DIRECTION_STEP_CELLS,
                view.map_size,
            );
            commands.push(Command::Move {
                entity_id: unit.id,
                target_rx: dest.0,
                target_ry: dest.1,
            });
        }
    }
    orders.push_neural(commands);
    state.hidden = out.hidden.iter().map(|value| value.to_bits()).collect();
    state.targets = next_targets;
    state.controlled = controlled.into_iter().collect();
    if first_decision {
        log.push(format!(
            "neural attack: {} attackers vs {} targets around ({}, {}) ({} in radius)",
            friendlies.len(),
            targets.len(),
            center.0,
            center.1,
            targets.iter().filter(|target| target.in_zone).count()
        ));
    }
    true
}

/// How often a human house's attack command helicopter makes a decision.
const PLAYER_ATTACK_INTERVAL: u32 = 30;

fn is_attack_post(sim: &Simulation, type_id: InternedId) -> bool {
    sim.interner().resolve(type_id) == "ATTACK_AWACS"
}

/// Run the player-side neural attack layer for every human house that owns an
/// operational `ATTACK_AWACS` Attack Command Helicopter.
pub(crate) fn run_player_attack_posts(
    sim: &mut Simulation,
    rules: &RuleSet,
    effects: &mut FrameEffects<'_>,
) -> bool {
    let frame = sim.session().battle_frame();
    let due: Vec<InternedId> = sim
        .houses()
        .order()
        .iter()
        .copied()
        .filter(|&owner| {
            sim.houses().get(&owner).is_some_and(|house| {
                house.is_human()
                    && house.player_control()
                    && !house.is_defeated()
                    && !house.plays_commander()
                    && !house.multiplay_passive()
                    && house.neural_attack().next_think <= frame
            })
        })
        .collect();
    if due.is_empty() {
        return false;
    }
    let profiles = model::Profiles::new(sim.interner(), rules);
    let mut spawned = false;
    for owner in due {
        let Some(view) = View::read(sim, rules, &profiles, owner, false, false) else {
            continue;
        };
        let post = view
            .own
            .iter()
            .find(|object| {
                object.hp > 0
                    && !matches!(object.mission, Some(MissionType::Selling))
                    && is_attack_post(sim, object.type_id)
            })
            .map(|object| (object.id, object.cell));
        let Some((post_id, post_cell)) = post else {
            if let Some(state) = sim.neural_attack_mut(owner) {
                state.hidden.clear();
                state.targets.clear();
                state.controlled.clear();
                state.post = None;
                state.center = None;
                state.next_think = frame.saturating_add(PLAYER_ATTACK_INTERVAL);
            }
            continue;
        };
        let center = sim
            .houses()
            .get(&owner)
            .and_then(|house| house.neural_attack().center)
            .unwrap_or(post_cell);
        let mut neural = sim
            .neural_attack_mut(owner)
            .map(std::mem::take)
            .unwrap_or_default();
        let live: std::collections::BTreeSet<u64> = view.own.iter().map(|o| o.id).collect();
        neural.manual.retain(|id| live.contains(id));
        neural.post = Some(post_id);
        let mut orders = Orders::new(owner, sim.session().tick(), frame);
        let mut log = Vec::new();
        apply(
            sim,
            &view,
            &profiles,
            center,
            &mut neural,
            &mut orders,
            &mut log,
        );
        neural.next_think = frame.saturating_add(PLAYER_ATTACK_INTERVAL);
        let groups = orders.into_groups();
        if let Some(state) = sim.neural_attack_mut(owner) {
            *state = neural;
        }
        if !log.is_empty() {
            super::report(sim, owner, frame, log);
        }
        if !groups.is_empty() {
            spawned |= sim.apply_house_order_groups(groups, rules, effects);
        }
    }
    spawned
}

#[cfg(all(test, tests_sim_commander))]
mod tests {
    use super::*;

    fn read_f32_cursor(data: &[u8], off: &mut usize, n: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let b = &data[*off..*off + 4];
            out.push(f32::from_le_bytes([b[0], b[1], b[2], b[3]]));
            *off += 4;
        }
        out
    }

    fn read_u8_cursor(data: &[u8], off: &mut usize, n: usize) -> Vec<bool> {
        let out = data[*off..*off + n].iter().map(|&v| v != 0).collect();
        *off += n;
        out
    }

    #[test]
    fn matches_pytorch_reference_probe() {
        let data: &[u8] = include_bytes!("neural_attack_probe.bin");
        let mut off = 0usize;
        let f = read_f32_cursor(data, &mut off, F * DF);
        let e = read_f32_cursor(data, &mut off, E * DE);
        let f_mask = read_u8_cursor(data, &mut off, F);
        let e_mask = read_u8_cursor(data, &mut off, E);
        let g = read_f32_cursor(data, &mut off, DG);
        let action_mask = read_u8_cursor(data, &mut off, F * NACT);
        let hidden_v = read_f32_cursor(data, &mut off, D);
        let expected_logits = read_f32_cursor(data, &mut off, F * NACT);
        let expected_hidden = read_f32_cursor(data, &mut off, D);
        let mut expected_actions = Vec::new();
        for _ in 0..F {
            let b = &data[off..off + 4];
            expected_actions.push(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
            off += 4;
        }
        let expected_value = read_f32_cursor(data, &mut off, 1)[0];
        assert_eq!(off, data.len());
        let mut hidden = [0.0f32; D];
        hidden.copy_from_slice(&hidden_v);
        let out = forward(&f, &e, &f_mask, &e_mask, &g, &action_mask, &hidden);
        assert_eq!(out.actions.to_vec(), expected_actions);
        let mut max_logit_diff = 0.0f32;
        for (a, b) in out.logits.iter().zip(expected_logits.iter()) {
            max_logit_diff = max_logit_diff.max((a - b).abs());
        }
        assert!(max_logit_diff < 1.0e-3, "logit max abs diff {max_logit_diff}");
        let mut max_hidden_diff = 0.0f32;
        for (a, b) in out.hidden.iter().zip(expected_hidden.iter()) {
            max_hidden_diff = max_hidden_diff.max((a - b).abs());
        }
        assert!(max_hidden_diff < 1.0e-3, "hidden max abs diff {max_hidden_diff}");
        assert!((out.value - expected_value).abs() < 1.0e-3);
    }

    fn attack_rules() -> crate::rules::ruleset::RuleSet {
        use crate::sim::arena_fixture::clear_ground_ini;
        crate::rules::ruleset::RuleSet::from_ini(&clear_ground_ini(
            "[Countries]\n0=Americans\n1=Russians\n\
             [VehicleTypes]\n0=ATTACK_AWACS\n1=TANK\n\
             [ATTACK_AWACS]\nStrength=240\nCost=1500\nSight=12\nSpeed=11\nOwner=Americans,Russians\nUIName=NAME:ATTACK_AWACS\n\
             [TANK]\nStrength=300\nCost=700\nSight=8\nSpeed=6\nOwner=Americans,Russians\n\
             Primary=Gun\n\
             [Gun]\nDamage=50\nROF=30\nRange=5\nWarhead=AP\nProjectile=SHELL\n\
             [SHELL]\nAG=yes\n\
             [Warheads]\n0=AP\n\
             [AP]\nVerses=100%,100%,100%,100%,100%,100%,100%,100%,100%,100%,100%\n",
        ))
        .unwrap()
    }

    fn attack_world() -> (Simulation, InternedId, u64, u64, u64) {
        use crate::sim::arena_fixture::rival_arena;
        let rules = attack_rules();
        let mut sim = rival_arena(&rules, 123);
        sim.intern_rule_type_ids(&rules);
        sim.resolve_type_handles(&rules);
        let owner = sim.interner().get("Russians").unwrap();
        {
            let house = sim.houses_mut_for_test().get_mut(&owner).unwrap();
            house.set_is_human_for_test(true);
            house.set_player_control_for_test(true);
            house.set_base_center_for_test(Some((16, 16)));
        }
        let post = sim
            .spawn_object("ATTACK_AWACS", "Russians", 16, 16, 0, &rules)
            .unwrap();
        let tank = sim
            .spawn_object("TANK", "Russians", 14, 16, 0, &rules)
            .unwrap();
        let enemy = sim
            .spawn_object("TANK", "Americans", 30, 16, 0, &rules)
            .unwrap();
        let _ = FrameEffects::default();
        (sim, owner, post, tank, enemy)
    }

    #[test]
    fn attack_post_activates_and_designates_center() {
        use crate::sim::command::Command;
        use crate::sim::world::FrameEffects;
        let (mut sim, owner, _post, tank, enemy) = attack_world();
        let rules = attack_rules();
        let mut effects = FrameEffects::default();
        run_player_attack_posts(&mut sim, &rules, &mut effects);
        let state = sim.houses()[&owner].neural_attack().clone();
        assert!(state.post.is_some(), "attack post activates");
        assert_eq!(state.next_think, 30);
        assert_eq!(state.center, None, "default centre is the helicopter cell");
        assert!(
            state.controlled.contains(&tank),
            "nearby tank is taken over around the post"
        );

        // Designate an attack centre far from the tank: the old tank is
        // released (Guard), and the centre is recorded.
        let post = state.post.unwrap();
        sim.session_mut_for_test().set_binary_frame_for_test(30);
        assert!(sim.apply_command(
            "Russians",
            &Command::NeuralAttackCenter {
                post_id: post,
                target_rx: 30,
                target_ry: 16,
            },
            Some(&rules),
        ));
        assert_eq!(sim.houses()[&owner].neural_attack().center, Some((30, 16)));
        assert!(sim.houses()[&owner].neural_attack().hidden.is_empty());
        let _ = enemy;
    }

    #[test]
    fn attack_post_attacks_targets_inside_designated_center() {
        use crate::sim::world::FrameEffects;
        let (mut sim, owner, _post, tank, enemy) = attack_world();
        let rules = attack_rules();
        let mut effects = FrameEffects::default();
        // Tank at (14,16) and enemy at (30,16) are both outside 24 cells of
        // the helicopter? Tank is inside; enemy 14 away from post -> inside.
        run_player_attack_posts(&mut sim, &rules, &mut effects);
        let state = sim.houses()[&owner].neural_attack().clone();
        assert_eq!(state.hidden.len(), D, "attack model ran with a target in radius");
        assert!(state.controlled.contains(&tank));
        let _ = enemy;
    }

    #[test]
    fn veterancy_multiplies_unit_value() {
        let rules = attack_rules();
        let mut sim = {
            use crate::sim::arena_fixture::rival_arena;
            rival_arena(&rules, 123)
        };
        sim.intern_rule_type_ids(&rules);
        sim.resolve_type_handles(&rules);
        let profiles = model::Profiles::new(sim.interner(), &rules);
        let tank = profiles
            .get(sim.interner().get("TANK").unwrap())
            .expect("tank profile");
        let rookie = model_value(tank, VeterancyRank::Rookie);
        let veteran = model_value(tank, VeterancyRank::Veteran);
        let elite = model_value(tank, VeterancyRank::Elite);
        assert!((rookie - 700.0 / 300.0).abs() < 1.0e-4);
        assert!((veteran - rookie * 2.0).abs() < 1.0e-4);
        assert!((elite - rookie * 3.0).abs() < 1.0e-4);
    }

    #[test]
    fn stop_on_attack_helicopter_cancels_attack_until_new_center() {
        use crate::sim::command::Command;
        use crate::sim::world::FrameEffects;
        let (mut sim, owner, post, tank, enemy) = attack_world();
        let rules = attack_rules();
        let mut effects = FrameEffects::default();
        run_player_attack_posts(&mut sim, &rules, &mut effects);
        assert!(sim.houses()[&owner].neural_attack().controlled.contains(&tank));

        assert!(sim.apply_command(
            "Russians",
            &Command::Stop { entity_id: post },
            Some(&rules),
        ));
        {
            let state = sim.houses()[&owner].neural_attack();
            assert!(state.suspended, "Stop marks the attack layer cancelled");
            assert_eq!(state.center, None);
            assert!(state.manual.is_empty());
            assert_eq!(state.next_think, 0);
        }
        // Next frame releases controlled units back to Guard and does not
        // retake them while the attack remains cancelled.
        run_player_attack_posts(&mut sim, &rules, &mut effects);
        let state = sim.houses()[&owner].neural_attack().clone();
        assert!(state.suspended);
        assert!(state.controlled.is_empty(), "cancelled layer releases units");
        assert!(state.hidden.is_empty());
        assert!(state.targets.is_empty());

        // Designating a new attack centre resumes control.
        assert!(sim.apply_command(
            "Russians",
            &Command::NeuralAttackCenter {
                post_id: post,
                target_rx: 30,
                target_ry: 16,
            },
            Some(&rules),
        ));
        assert!(!sim.houses()[&owner].neural_attack().suspended);
        run_player_attack_posts(&mut sim, &rules, &mut effects);
        assert!(sim.houses()[&owner].neural_attack().controlled.contains(&tank));
        let _ = enemy;
    }

    #[test]
    fn manual_roster_and_release_work() {
        use crate::sim::command::Command;
        use crate::sim::world::FrameEffects;
        let (mut sim, owner, post, tank, _enemy) = attack_world();
        let rules = attack_rules();
        let mut effects = FrameEffects::default();
        run_player_attack_posts(&mut sim, &rules, &mut effects);
        assert!(sim.apply_command(
            "Russians",
            &Command::NeuralAssign {
                post_id: post,
                unit_ids: vec![tank],
            },
            Some(&rules),
        ));
        {
            let state = sim.houses()[&owner].neural_attack();
            assert_eq!(state.manual, vec![tank]);
            assert!(sim.houses()[&owner].neural_post().manual.is_empty());
        }
        // A remote centre with a manual roster still controls the assigned
        // unit regardless of distance.
        assert!(sim.apply_command(
            "Russians",
            &Command::NeuralAttackCenter {
                post_id: post,
                target_rx: 40,
                target_ry: 40,
            },
            Some(&rules),
        ));
        sim.session_mut_for_test().set_binary_frame_for_test(30);
        run_player_attack_posts(&mut sim, &rules, &mut effects);
        let state = sim.houses()[&owner].neural_attack().clone();
        assert!(state.controlled.contains(&tank));
    }
}
