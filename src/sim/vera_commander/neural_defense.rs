// Copyright (c) 2026 Halvor Nikolai Rusten and VERA20K contributors.
// SPDX-License-Identifier: GPL-3.0-only
// Additional GPLv3 Section 7 terms apply where applicable; see LEGAL.md.

//! Pure-Rust inference for the AWACS defender v13 policy.
//!
//! Experimental trial: reads the same 26-slot entity observation used by the
//! Python training harness and runs the trained entity transformer + GRU
//! (276,105 f32 parameters) with no Python, Torch or ONNX runtime. The
//! weights are embedded with `include_bytes!` so every peer with the same
//! executable uses identical bytes.

use std::sync::OnceLock;

use crate::rules::mission_data::MissionType;
use crate::rules::ruleset::RuleSet;
use crate::sim::combat::veterancy::VeterancyRank;
use crate::sim::command::Command;
use crate::sim::commander_state::NeuralDefenseState;
use crate::sim::intern::InternedId;
use crate::sim::world::{FrameEffects, Simulation};

use super::army::Orders;
use super::model::{self, Kind, Profile, Profiles};
use super::view::{Own, Seen, View};

pub(crate) const F: usize = 26;
pub(crate) const E: usize = 26;
const DF: usize = 18;
const DE: usize = 15;
const DG: usize = 8;
pub(crate) const D: usize = 96;
const HD: usize = 24;
const HEADS: usize = 4;
const FF: usize = 192;
const LAYERS: usize = 2;
pub(crate) const NDIR: usize = 8;
pub(crate) const NACT: usize = E + 1 + NDIR;
pub(crate) const T: usize = F + E + 1;
pub(crate) const NEG_INF: f32 = -1.0e9;

static WEIGHT_BYTES: &[u8] = include_bytes!("neural_defense_weights.bin");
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
                276_105,
                "unexpected neural_defense_weights.bin size"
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
            assert_eq!(p, w.len(), "neural_defense weight layout mismatch");
            m
        })
    }
}

fn gelu(x: f32) -> f32 {
    // PyTorch nn.GELU() default: 0.5 * x * (1 + erf(x / sqrt(2))).
    // Abramowitz-Stegun 7.1.26 erf approximation.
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
    // Layer input -> norm1.
    let mut normed = vec![0.0f32; T * D];
    for t in 0..T {
        layer_norm(
            &tokens[t * D..(t + 1) * D],
            layer.norm1_w,
            layer.norm1_b,
            &mut normed[t * D..(t + 1) * D],
        );
    }
    // Q, K, V projections: in_proj rows are [Q; K; V].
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
                            let vj = &qkv[j * 3 * D + 2 * D + hoff..j * 3 * D + 2 * D + hoff + HD];
                            acc += scores[j] * inv * vj[d];
                        }
                    }
                    ctx[i * D + hoff + d] = acc;
                }
            }
        }
    }
    // Output projection + residual.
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
    // Norm2 + feed-forward + residual.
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
    #[allow(
        dead_code,
        reason = "checked against the PyTorch reference probe in tests"
    )]
    pub logits: Vec<f32>,
    #[allow(
        dead_code,
        reason = "checked against the PyTorch reference probe in tests"
    )]
    pub value: f32,
    pub hidden: [f32; D],
}

/// One deterministic defender decision for the 26 friendly / 26 enemy slots.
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

    // Pooled embedding over existing entity tokens + global token.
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

    // GRU cell: h' = (1 - z) * n + z * h.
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

    // Add memory to every token output and to the pooled value input.
    for t in 0..T {
        for d in 0..D {
            tokens[t * D + d] += mem[d];
        }
    }
    for d in 0..D {
        pooled[d] += mem[d];
    }

    // q for friendly slots, k for enemy slots.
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

    // Scalar value head (only for parity checks; not used to choose orders).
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
// VERA battlefield adapter (experimental `NeuralDefense=` layer)
// ---------------------------------------------------------------------------

/// Cells from the base centre that correspond to the trained warning radius
/// of 20 model units. Also the trained target zone (`inside`).
pub(crate) const WARNING_CELLS: f32 = 24.0;
/// Cells from the base centre matching the trained defend radius of 15.
pub(crate) const DEFEND_CELLS: f32 = 18.0;
/// Own mobile units farther than this from the base stay under the native
/// commander, so an attack group away from home is never hijacked.
pub(crate) const LEASH_CELLS: f32 = 40.0;
/// A unit already taken over before stays attached up to this far while the
/// fight lasts (so it can chase past the 40-cell selection leash), but never
/// follows a fleeing enemy across the map.
pub(crate) const STICKY_LEASH_CELLS: f32 = 48.0;
/// A recalled defender walks back to this distance from the anchor.
const RECALL_RING_CELLS: f32 = 6.0;
/// A direction action walks this many cells per think (2 seconds).
pub(crate) const DIRECTION_STEP_CELLS: f32 = 3.0;
/// Trained switch cooldown: 3 seconds at 15 logic frames per second.
pub(crate) const SWITCH_FRAMES: u32 = 45;
pub(crate) const UPGRADE_THRESHOLD: f32 = 1.5;
/// Training episode length used by the `t / max_time` global feature.
pub(crate) const TRAINED_MATCH_SECONDS: f32 = 180.0;
pub(crate) const LOGIC_FPS: f32 = 15.0;

/// Type bucket order must match the Python harness's sorted mobile type names:
/// `aircraft, anti_air, artillery, infantry, tank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Bucket {
    Aircraft = 0,
    AntiAir = 1,
    Artillery = 2,
    Infantry = 3,
    Tank = 4,
}

impl Bucket {
    pub(crate) fn index(self) -> usize {
        self as usize
    }

    pub(crate) fn base_threat(self) -> f32 {
        match self {
            Self::Aircraft => 4.0,
            Self::AntiAir => 2.0,
            Self::Artillery => 5.0,
            Self::Infantry => 1.0,
            Self::Tank => 3.0,
        }
    }
}

pub(crate) fn classify(kind: Kind, profile: &Profile) -> Bucket {
    match kind {
        Kind::Air => Bucket::Aircraft,
        Kind::Infantry => {
            if profile.ground_range == 0 && profile.air_range > 0 {
                Bucket::AntiAir
            } else {
                Bucket::Infantry
            }
        }
        _ => {
            if profile.ground_range == 0 && profile.air_range > 0 {
                Bucket::AntiAir
            } else if profile.splash >= 2 || (profile.range >= 9 && profile.speed <= 5) {
                Bucket::Artillery
            } else {
                Bucket::Tank
            }
        }
    }
}

/// Shot damage equivalent, calibrated so a tank's gun lands near the trained
/// per-shot value. `Profile::vs_*` counts damage per 1000 frames.
pub(crate) fn shot_damage(profile: &Profile) -> f32 {
    let rate = profile
        .vs_ground
        .iter()
        .chain(profile.vs_air.iter())
        .chain(profile.sortie.iter())
        .copied()
        .max()
        .unwrap_or(0)
        .max(0) as f32;
    (rate / 60.0).clamp(1.0, 200.0)
}

/// Training-scale speed (model units per second); the observation divides by
/// `speed_scale = 3`.
pub(crate) fn model_speed(profile: &Profile) -> f32 {
    (profile.speed.max(0) as f32 / 6.0).min(3.0)
}

pub(crate) fn model_value(profile: &Profile, rank: VeterancyRank) -> f32 {
    let base = (profile.cost.max(0) as f32 / 300.0).clamp(1.0, 8.0);
    let multiplier = match rank {
        VeterancyRank::Rookie => 1.0,
        VeterancyRank::Veteran => 2.0,
        VeterancyRank::Elite => 3.0,
    };
    base * multiplier
}

#[derive(Clone, Debug)]
pub(crate) struct FriendlyUnit {
    pub id: u64,
    pub cell: (u16, u16),
    pub hp_ratio: f32,
    pub speed: f32,
    pub range: f32,
    pub damage: f32,
    pub cooldown_remaining: f32,
    pub target_id: Option<u64>,
    pub assigned_frame: Option<u32>,
    pub mission_moving: bool,
    pub mission: Option<MissionType>,
    pub bucket: Bucket,
    pub value: f32,
}

impl FriendlyUnit {
    pub(crate) fn from_own(
        unit: &Own,
        profile: &Profile,
        assigned: Option<(u64, u32)>,
        rank: VeterancyRank,
    ) -> Self {
        let bucket = classify(unit.kind, profile);
        let max_hp = profile.hp.max(1) as f32;
        let range = profile
            .ground_range
            .max(profile.air_range)
            .max(profile.range)
            .max(0) as f32;
        Self {
            id: unit.id,
            cell: unit.cell,
            hp_ratio: (unit.hp as f32 / max_hp).clamp(0.0, 1.0),
            speed: model_speed(profile),
            range,
            damage: shot_damage(profile),
            cooldown_remaining: if unit.ammo_full { 0.0 } else { 0.5 },
            target_id: assigned.map(|(target, _)| target),
            assigned_frame: assigned.map(|(_, since)| since),
            mission_moving: matches!(
                unit.mission,
                Some(MissionType::Move | MissionType::AttackMove)
            ),
            mission: unit.mission,
            bucket,
            value: model_value(profile, rank),
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct EnemyUnit {
    pub id: u64,
    pub cell: (u16, u16),
    pub hp_ratio: f32,
    pub speed: f32,
    pub range: f32,
    pub damage: f32,
    pub threat: f32,
    pub in_zone: bool,
    pub bucket: Bucket,
    pub value: f32,
}

impl EnemyUnit {
    pub(crate) fn from_seen(
        seen: &Seen,
        profile: &Profile,
        base: (u16, u16),
        rank: VeterancyRank,
    ) -> Self {
        let bucket = classify(seen.kind, profile);
        let max_hp = profile.hp.max(1) as f32;
        let hp_ratio = (seen.hp as f32 / max_hp).clamp(0.0, 1.0);
        let range = profile
            .ground_range
            .max(profile.air_range)
            .max(profile.range)
            .max(0) as f32;
        let dx = i64::from(seen.cell.0) - i64::from(base.0);
        let dy = i64::from(seen.cell.1) - i64::from(base.1);
        let in_zone = (dx * dx + dy * dy) as f64 <= f64::from(WARNING_CELLS).powi(2) + 1.0e-6;
        Self {
            id: seen.id,
            cell: seen.cell,
            hp_ratio,
            speed: model_speed(profile),
            range,
            damage: shot_damage(profile),
            threat: bucket.base_threat() * (0.5 + 0.5 * hp_ratio),
            in_zone,
            bucket,
            value: model_value(profile, rank),
        }
    }
}

pub(crate) struct Encoded {
    pub friendly: Vec<f32>,
    pub enemy: Vec<f32>,
    pub friendly_mask: Vec<bool>,
    pub enemy_mask: Vec<bool>,
    pub global: [f32; DG],
    pub action_mask: Vec<bool>,
}

pub(crate) fn can_attack(bucket: Bucket, air: bool) -> bool {
    // Matches the trained unit types: only anti-air fires at aircraft, and
    // every other bucket fires at ground targets.
    (bucket == Bucket::AntiAir) == air
}

pub(crate) fn model_pos(cell: (u16, u16), base: (u16, u16)) -> (f32, f32) {
    let scale = 20.0 / WARNING_CELLS;
    let x = (f32::from(cell.0) - f32::from(base.0)) * scale;
    let y = (f32::from(cell.1) - f32::from(base.1)) * scale;
    (x, y)
}

pub(crate) fn cell_distance(a: (u16, u16), b: (u16, u16)) -> f32 {
    let dx = f32::from(a.0) - f32::from(b.0);
    let dy = f32::from(a.1) - f32::from(b.1);
    (dx * dx + dy * dy).sqrt()
}

/// Encode the trained defender v13 observation (schema 1, dynamic value,
/// no coordination features) from VERA units.
pub(crate) fn build_observation(
    frame: u32,
    base: (u16, u16),
    protected_hp: f32,
    friendlies: &[FriendlyUnit],
    enemies: &[EnemyUnit],
    enemy_total: usize,
) -> Encoded {
    assert!(friendlies.len() <= F);
    assert!(enemies.len() <= E);
    let pos_scale = 45.0f32;
    let speed_scale = 3.0f32;
    let range_scale = 10.0f32;
    let damage_scale = 30.0f32;
    let threat_scale = 5.0f32;
    let value_scale = 10.0f32;
    let switch_seconds = SWITCH_FRAMES as f32 / LOGIC_FPS;

    let mut enemy_slot = std::collections::BTreeMap::new();
    for (j, enemy) in enemies.iter().enumerate() {
        enemy_slot.insert(enemy.id, j);
    }

    let mut friendly_feat = vec![0.0f32; F * DF];
    let mut friendly_mask = vec![false; F];
    let mut action_mask = vec![false; F * NACT];
    for (i, unit) in friendlies.iter().enumerate() {
        friendly_mask[i] = true;
        let (mx, my) = model_pos(unit.cell, base);
        let inside = cell_distance(unit.cell, base) <= WARNING_CELLS + 1.0e-4;
        let target_slot = unit.target_id.and_then(|id| enemy_slot.get(&id).copied());
        let (moving, attacking) = if unit.mission_moving {
            (1.0, 0.0)
        } else if let Some(j) = target_slot {
            if cell_distance(unit.cell, enemies[j].cell) <= unit.range + 1.0e-4 {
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
        let feat = &mut friendly_feat[i * DF..(i + 1) * DF];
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

        action_mask[i * NACT] = true;
        let prev = unit.target_id.and_then(|id| {
            enemy_slot.get(&id).map(|&j| {
                let current_ok = can_attack(unit.bucket, enemies[j].bucket == Bucket::Aircraft)
                    && enemies[j].in_zone;
                (j, current_ok)
            })
        });
        let locked_until = unit
            .assigned_frame
            .map(|since| since.saturating_add(SWITCH_FRAMES));
        for (j, enemy) in enemies.iter().enumerate() {
            let air = enemy.bucket == Bucket::Aircraft;
            if !enemy.in_zone || !can_attack(unit.bucket, air) {
                continue;
            }
            let mut legal = true;
            if let Some((prev_slot, current_ok)) = prev {
                let same = prev_slot == j;
                if !same
                    && current_ok
                    && locked_until.is_some_and(|until| frame < until)
                    && enemy.threat < enemies[prev_slot].threat * UPGRADE_THRESHOLD
                {
                    legal = false;
                }
            }
            action_mask[i * NACT + 1 + j] = legal;
        }
        for a in 0..NDIR {
            action_mask[i * NACT + 1 + E + a] = true;
        }
    }

    let mut enemy_feat = vec![0.0f32; E * DE];
    let mut enemy_mask = vec![false; E];
    for (j, enemy) in enemies.iter().enumerate() {
        enemy_mask[j] = true;
        let (mx, my) = model_pos(enemy.cell, base);
        let feat = &mut enemy_feat[j * DE..(j + 1) * DE];
        feat[0] = mx / pos_scale;
        feat[1] = my / pos_scale;
        feat[2] = enemy.hp_ratio;
        feat[3] = enemy.speed / speed_scale;
        feat[4] = enemy.range / range_scale;
        feat[5] = enemy.damage / damage_scale;
        feat[6] = enemy.threat / threat_scale;
        feat[7] = 0.0; // all selected enemies are mobile units
        feat[8] = if enemy.in_zone { 1.0 } else { 0.0 };
        feat[9 + enemy.bucket.index()] = 1.0;
        feat[14] = enemy.value / value_scale;
    }

    let friendly_alive = friendlies.len() as f32;
    let enemy_count = enemy_total as f32;
    let high_threat = enemies.iter().any(|enemy| enemy.threat >= 4.0);
    let global = [
        (frame as f32 / LOGIC_FPS / TRAINED_MATCH_SECONDS).clamp(0.0, 1.0),
        20.0 / pos_scale,
        15.0 / pos_scale,
        protected_hp.clamp(0.0, 1.0),
        friendly_alive / F as f32,
        (enemy_count / E as f32).min(1.0),
        if high_threat { 1.0 } else { 0.0 },
        1.0,
    ];

    Encoded {
        friendly: friendly_feat,
        enemy: enemy_feat,
        friendly_mask,
        enemy_mask,
        global,
        action_mask,
    }
}

fn protected_hp_ratio(view: &View, profiles: &Profiles) -> f32 {
    let mut best: Option<(i32, f32)> = None;
    for object in &view.own {
        let Some(profile) = profiles.get(object.type_id) else {
            continue;
        };
        if !object.kind.building() || profile.hp <= 0 {
            continue;
        }
        let ratio = (object.hp as f32 / profile.hp as f32).clamp(0.0, 1.0);
        let priority = if profile.construction_yard { 2 } else { 1 };
        if best.is_none_or(|(p, _)| priority > p) {
            best = Some((priority, ratio));
        }
    }
    best.map_or(1.0, |(_, ratio)| ratio)
}

pub(crate) fn clamp_cell(x: f32, y: f32, map_size: (u16, u16)) -> (u16, u16) {
    let cx = x
        .round()
        .clamp(0.0, f32::from(map_size.0.saturating_sub(1))) as u16;
    let cy = y
        .round()
        .clamp(0.0, f32::from(map_size.1.saturating_sub(1))) as u16;
    (cx, cy)
}

/// Run one neural decision for this commander think. Returns whether it took
/// over any units. Does nothing (and clears recurrent state) unless an enemy
/// combat unit is inside the neural warning radius.
pub(crate) fn apply(
    sim: &Simulation,
    view: &View,
    profiles: &Profiles,
    state: &mut NeuralDefenseState,
    orders: &mut Orders<'_>,
    log: &mut Vec<String>,
) -> bool {
    let base = view.base_center;
    let enemy_warning_sq = i64::from(WARNING_CELLS as u32).pow(2).saturating_add(1);
    let mut enemies: Vec<EnemyUnit> = view
        .seen
        .iter()
        .filter(|seen| {
            seen.kind.fights() && !matches!(seen.kind, Kind::Naval) && !seen.invulnerable
        })
        .filter_map(|seen| {
            profiles
                .get(seen.type_id)
                .map(|profile| {
                    let rank = sim
                        .entities()
                        .get(seen.id)
                        .map_or(VeterancyRank::Rookie, |e| e.veterancy.rank_kind());
                    EnemyUnit::from_seen(seen, profile, base, rank)
                })
        })
        .collect();
    let enemy_total = enemies.len();
    let threat_present = enemies.iter().any(|enemy| {
        let dx = i64::from(enemy.cell.0) - i64::from(base.0);
        let dy = i64::from(enemy.cell.1) - i64::from(base.1);
        dx * dx + dy * dy <= enemy_warning_sq
    });
    if !threat_present {
        let mut released = Vec::new();
        if state.post.is_some() {
            let previous: std::collections::BTreeSet<u64> =
                state.controlled.iter().copied().collect();
            let keep = std::collections::BTreeSet::new();
            push_release_orders(view, base, &previous, &keep, &mut released);
            if !released.is_empty() {
                orders.push_neural(released);
            }
        }
        state.hidden.clear();
        state.targets.clear();
        state.controlled.clear();
        return false;
    }
    enemies.sort_by(|a, b| b.threat.total_cmp(&a.threat).then_with(|| a.id.cmp(&b.id)));
    enemies.truncate(E);
    enemies.sort_by_key(|enemy| enemy.id);

    let previous: std::collections::BTreeMap<u64, (u64, u32)> = state
        .targets
        .iter()
        .map(|&(unit, target, frame)| (unit, (target, frame)))
        .collect();
    let previous_controlled: std::collections::BTreeSet<u64> =
        state.controlled.iter().copied().collect();
    let manual: std::collections::BTreeSet<u64> = state.manual.iter().copied().collect();
    let manual_mode = !manual.is_empty();
    let frame = view.frame;
    let mut friendlies: Vec<(i32, FriendlyUnit)> = view
        .army()
        .filter(|unit| {
            matches!(unit.kind, Kind::Infantry | Kind::Vehicle)
                && !unit.docked
                && !unit.deployed
                && !unit.deploy_transitioning
                && !unit.invulnerable
                && !orders.held(unit.id)
                && state.post != Some(unit.id)
                && sim.interner().resolve(unit.type_id) != "ATTACK_AWACS"
                && if manual_mode {
                    manual.contains(&unit.id)
                } else {
                    model::distance_sq(unit.cell, base) <= (LEASH_CELLS as i32).pow(2)
                        || (previous_controlled.contains(&unit.id)
                            && model::distance_sq(unit.cell, base)
                                <= (STICKY_LEASH_CELLS as i32).pow(2))
                }
        })
        .filter_map(|unit| {
            let profile = profiles.get(unit.type_id)?;
            let key = if manual_mode || previous_controlled.contains(&unit.id) {
                0
            } else {
                model::distance_sq(unit.cell, base)
            };
            Some((
                key,
                FriendlyUnit::from_own(
                    unit,
                    profile,
                    previous.get(&unit.id).copied(),
                    sim.entities()
                        .get(unit.id)
                        .map_or(VeterancyRank::Rookie, |e| e.veterancy.rank_kind()),
                ),
            ))
        })
        .collect();
    friendlies.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.id.cmp(&b.1.id)));
    friendlies.truncate(F);
    friendlies.sort_by_key(|(_, unit)| unit.id);
    let friendlies: Vec<FriendlyUnit> = friendlies.into_iter().map(|(_, unit)| unit).collect();
    if friendlies.is_empty() {
        let mut released = Vec::new();
        if state.post.is_some() {
            let keep = std::collections::BTreeSet::new();
            push_release_orders(view, base, &previous_controlled, &keep, &mut released);
            if !released.is_empty() {
                orders.push_neural(released);
            }
        }
        state.hidden.clear();
        state.targets.clear();
        state.controlled.clear();
        return false;
    }

    let first_decision = state.hidden.len() != D;
    let mut hidden = [0.0f32; D];
    if !first_decision {
        for (slot, bits) in hidden.iter_mut().zip(state.hidden.iter()) {
            *slot = f32::from_bits(*bits);
        }
    }
    let encoded = build_observation(
        frame,
        base,
        protected_hp_ratio(view, profiles),
        &friendlies,
        &enemies,
        enemy_total,
    );
    let out = forward(
        &encoded.friendly,
        &encoded.enemy,
        &encoded.friendly_mask,
        &encoded.enemy_mask,
        &encoded.global,
        &encoded.action_mask,
        &hidden,
    );

    let controlled: std::collections::BTreeSet<u64> =
        friendlies.iter().map(|unit| unit.id).collect();
    orders.drop_commands_for_units(&controlled);
    let mut commands = Vec::with_capacity(friendlies.len());
    if state.post.is_some() {
        // Units dropped from the roster (too far to keep chasing, or no
        // longer valid) must not stay on their last neural Attack order.
        push_release_orders(view, base, &previous_controlled, &controlled, &mut commands);
    }
    let mut targets = Vec::new();
    for (i, unit) in friendlies.iter().enumerate() {
        let action = out.actions[i];
        if action == 0 {
            // Noop: hold the defend circle. `Stop` would clear the unit's
            // native auto-acquire and leave it standing while enemies shoot
            // it; Area Guard cancels a previous neural Attack/Move while
            // keeping the unit's own engagement AI. If it is already on
            // Guard/Area Guard, leave it alone (re-issuing the mission every
            // think also resets its target scan).
            if cell_distance(unit.cell, base) > DEFEND_CELLS + 1.0e-4 {
                let dx = f32::from(unit.cell.0) - f32::from(base.0);
                let dy = f32::from(unit.cell.1) - f32::from(base.1);
                let dist = (dx * dx + dy * dy).sqrt().max(1.0e-6);
                let dest = clamp_cell(
                    f32::from(base.0) + dx / dist * DEFEND_CELLS,
                    f32::from(base.1) + dy / dist * DEFEND_CELLS,
                    view.map_size,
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
        } else if action <= enemies.len() {
            let target = &enemies[action - 1];
            let same_target = previous
                .get(&unit.id)
                .is_some_and(|&(previous_target, _)| previous_target == target.id);
            // Re-issuing the same Attack every think restarts the native
            // mission and path and can freeze the defender in place. Keep
            // the current mission as long as it is still attacking the same
            // target; only a changed target (or an interrupted unit) needs a
            // fresh order.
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
            targets.push((unit.id, target.id, since));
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
    state.targets = targets;
    state.controlled = controlled.iter().copied().collect();
    if first_decision {
        log.push(format!(
            "neural defense: {} local defenders vs {} enemies in view ({} in warning)",
            friendlies.len(),
            enemies.len(),
            enemies.iter().filter(|enemy| enemy.in_zone).count()
        ));
    }
    true
}

/// Order a defender that left the neural roster (threat ended, or it chased
/// beyond the sticky leash) to stop chasing: units outside the defend circle
/// walk back to a ring near `base`, the rest simply return to Area Guard so
/// their own auto-acquire keeps working.
fn push_release_orders(
    view: &View,
    base: (u16, u16),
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
            || !matches!(unit.kind, Kind::Infantry | Kind::Vehicle)
        {
            continue;
        }
        if cell_distance(unit.cell, base) > DEFEND_CELLS + 1.0e-4 {
            let dx = f32::from(unit.cell.0) - f32::from(base.0);
            let dy = f32::from(unit.cell.1) - f32::from(base.1);
            let dist = (dx * dx + dy * dy).sqrt().max(1.0e-6);
            let dest = clamp_cell(
                f32::from(base.0) + dx / dist * RECALL_RING_CELLS,
                f32::from(base.1) + dy / dist * RECALL_RING_CELLS,
                view.map_size,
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
}

/// Where a player's neural post should centre its defence this think: the
/// base centre while an enemy is inside its warning radius, otherwise the
/// nearest own building or fighter that an enemy ground unit is closing on.
/// This lets an outlying expansion or forward group be defended instead of
/// only the main base. Returns `None` when nothing is threatened.
///
/// Auto-controlled defenders (`ignored`) and fighters far beyond the home
/// leash do not anchor the defence: otherwise a unit chasing a fleeing enemy
/// would act as its own "threatened object" and keep running across the map.
/// Manually assigned units (`manual`) still anchor anywhere.
fn player_threat_anchor(
    sim: &Simulation,
    view: &View,
    profiles: &Profiles,
    ignored: &std::collections::BTreeSet<u64>,
    manual: &std::collections::BTreeSet<u64>,
) -> Option<(u16, u16)> {
    let enemies: Vec<(u16, u16)> = view
        .seen
        .iter()
        .filter(|seen| {
            seen.kind.fights()
                && !matches!(seen.kind, Kind::Naval)
                && !seen.invulnerable
                && profiles.get(seen.type_id).is_some()
        })
        .map(|seen| seen.cell)
        .collect();
    if enemies.is_empty() {
        return None;
    }
    let warn_sq = i64::from(WARNING_CELLS as u32).pow(2);
    let within = |a: (u16, u16), b: (u16, u16)| {
        let dx = i64::from(a.0) - i64::from(b.0);
        let dy = i64::from(a.1) - i64::from(b.1);
        dx * dx + dy * dy <= warn_sq
    };
    let base = view.base_center;
    if enemies.iter().any(|&enemy| within(enemy, base)) {
        return Some(base);
    }
    let mut best: Option<(i64, (u16, u16))> = None;
    let home_sq = i64::from(LEASH_CELLS as u32).pow(2);
    for object in &view.own {
        if object.hp == 0 || ignored.contains(&object.id) {
            continue;
        }
        let is_awacs = sim.interner().resolve(object.type_id) == "AWACS";
        let is_protected = object.kind.building()
            || is_awacs
            || (object.kind.fights()
                && (manual.contains(&object.id)
                    || model::distance_sq(object.cell, base) <= home_sq as i32));
        if !is_protected {
            continue;
        }
        let nearest = enemies
            .iter()
            .filter(|&&enemy| within(enemy, object.cell))
            .map(|&enemy| {
                let dx = i64::from(enemy.0) - i64::from(object.cell.0);
                let dy = i64::from(enemy.1) - i64::from(object.cell.1);
                dx * dx + dy * dy
            })
            .min();
        if let Some(distance) = nearest
            && best.is_none_or(|(closest, _)| distance < closest)
        {
            best = Some((distance, object.cell));
        }
    }
    best.map(|(_, cell)| cell)
}

/// How often a human house's neural command post makes a decision (`30`
/// frames, the same two-second cadence as a VERA AI commander think).
const PLAYER_POST_INTERVAL: u32 = 30;

/// Run the experimental player-side neural command post for every human house
/// that owns an operational radar building (`Radar=yes`, e.g. an Airforce
/// Command Headquarters or Radar Tower), or the AWACS Command Helicopter mod's
/// `AWACS` unit. Such an object is the trial's "command post": while it
/// stands, the house's own local defenders use the bundled defender model only
/// when enemies enter the neural warning radius. Without a post the house is
/// never touched. An `AWACS` is preferred when both are present.
pub(crate) fn run_player_posts(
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
                    && house.neural_post().next_think <= frame
            })
        })
        .collect();
    if due.is_empty() {
        return false;
    }
    let profiles = model::Profiles::new(sim.interner(), rules);
    let mut spawned = false;
    for owner in due {
        let Some(mut view) = View::read(sim, rules, &profiles, owner, false, false) else {
            continue;
        };
        let post = view
            .own
            .iter()
            .find(|object| {
                object.hp > 0
                    && !matches!(object.mission, Some(MissionType::Selling))
                    && sim.interner().resolve(object.type_id) == "AWACS"
            })
            .or_else(|| {
                view.own.iter().find(|object| {
                    object.kind.building()
                        && object.hp > 0
                        && !matches!(object.mission, Some(MissionType::Selling))
                        && rules
                            .object(sim.interner().resolve(object.type_id))
                            .is_some_and(|kind| kind.radar)
                })
            })
            .map(|object| object.id);
        let Some(post) = post else {
            if let Some(state) = sim.neural_post_mut(owner) {
                state.hidden.clear();
                state.targets.clear();
                state.controlled.clear();
                state.post = None;
                state.next_think = frame.saturating_add(PLAYER_POST_INTERVAL);
            }
            continue;
        };
        let (controlled_before, manual_before) = sim
            .houses()
            .get(&owner)
            .map(|house| {
                let state = house.neural_post();
                (
                    state
                        .controlled
                        .iter()
                        .copied()
                        .collect::<std::collections::BTreeSet<u64>>(),
                    state
                        .manual
                        .iter()
                        .copied()
                        .collect::<std::collections::BTreeSet<u64>>(),
                )
            })
            .unwrap_or_default();
        let ignored = if manual_before.is_empty() {
            controlled_before
        } else {
            std::collections::BTreeSet::new()
        };
        if let Some(anchor) = player_threat_anchor(sim, &view, &profiles, &ignored, &manual_before)
        {
            view.base_center = anchor;
        }
        let mut neural = sim
            .neural_post_mut(owner)
            .map(std::mem::take)
            .unwrap_or_default();
        let live: std::collections::BTreeSet<u64> = view.own.iter().map(|o| o.id).collect();
        neural.manual.retain(|id| live.contains(id));
        neural.post = Some(post);
        let mut orders = Orders::new(owner, sim.session().tick(), frame);
        let mut log = Vec::new();
        apply(sim, &view, &profiles, &mut neural, &mut orders, &mut log);
        neural.next_think = frame.saturating_add(PLAYER_POST_INTERVAL);
        let groups = orders.into_groups();
        if let Some(state) = sim.neural_post_mut(owner) {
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
        let data: &[u8] = include_bytes!("neural_defense_probe.bin");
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
        assert!(
            max_logit_diff < 1.0e-3,
            "logit max abs diff {max_logit_diff}"
        );
        let mut max_hidden_diff = 0.0f32;
        for (a, b) in out.hidden.iter().zip(expected_hidden.iter()) {
            max_hidden_diff = max_hidden_diff.max((a - b).abs());
        }
        assert!(
            max_hidden_diff < 1.0e-3,
            "hidden max abs diff {max_hidden_diff}"
        );
        assert!(
            (out.value - expected_value).abs() < 1.0e-3,
            "value {} expected {}",
            out.value,
            expected_value
        );
    }

    fn friendly(id: u64, cell: (u16, u16), bucket: Bucket) -> FriendlyUnit {
        FriendlyUnit {
            id,
            cell,
            hp_ratio: 1.0,
            speed: 1.2,
            range: 5.0,
            damage: 15.0,
            cooldown_remaining: 0.0,
            target_id: None,
            assigned_frame: None,
            mission_moving: false,
            mission: None,
            bucket,
            value: 3.0,
        }
    }

    fn enemy(id: u64, cell: (u16, u16), bucket: Bucket, threat: f32, in_zone: bool) -> EnemyUnit {
        EnemyUnit {
            id,
            cell,
            hp_ratio: 1.0,
            speed: 1.2,
            range: 5.0,
            damage: 15.0,
            threat,
            in_zone,
            bucket,
            value: 3.0,
        }
    }

    #[test]
    fn observation_uses_the_trained_slots_and_action_layout() {
        let base = (32u16, 32u16);
        let tank = friendly(1, (34, 32), Bucket::Tank);
        let aa = friendly(2, (31, 32), Bucket::AntiAir);
        let ground = enemy(100, (37, 32), Bucket::Tank, 3.0, true);
        let outside = enemy(101, (65, 32), Bucket::Aircraft, 4.0, false);
        let inside_air = enemy(102, (42, 32), Bucket::Aircraft, 4.0, true);
        let encoded = build_observation(
            30,
            base,
            0.5,
            &[tank, aa],
            &[ground, outside, inside_air],
            7,
        );
        // 2 cells = 2 * 20/24 model units, then /45 for pos_scale.
        let expected_x = 2.0 * (20.0 / 24.0) / 45.0;
        assert!((encoded.friendly[0] - expected_x).abs() < 1.0e-6);
        assert!((encoded.friendly[2] - 1.0).abs() < 1.0e-6);
        assert!((encoded.friendly[4] - 0.5).abs() < 1.0e-6);
        assert!((encoded.friendly[12 + Bucket::Tank.index()] - 1.0).abs() < 1.0e-6);
        assert!((encoded.friendly[17] - 0.3).abs() < 1.0e-6);
        // Global: time/180s, radii, hp, counts, high threat, target zone.
        assert!((encoded.global[0] - 2.0 / 180.0).abs() < 1.0e-6);
        assert!((encoded.global[1] - 20.0 / 45.0).abs() < 1.0e-6);
        assert!((encoded.global[4] - 2.0 / 26.0).abs() < 1.0e-6);
        assert!((encoded.global[5] - 7.0 / 26.0).abs() < 1.0e-6);
        assert_eq!(encoded.global[6], 1.0);

        let row = |unit: usize, column: usize| encoded.action_mask[unit * NACT + column];
        // Tank slot: noop, ground target, the 8 directions; aircraft masked.
        assert!(row(0, 0));
        assert!(row(0, 1));
        assert!(!row(0, 2));
        assert!(!row(0, 3));
        for direction in 0..NDIR {
            assert!(row(0, 1 + E + direction));
        }
        // Anti-air slot: only the aircraft inside the warning radius.
        assert!(!row(1, 1));
        assert!(!row(1, 2));
        assert!(row(1, 3));
        assert!(
            !encoded.action_mask[F * NACT - 1],
            "empty slots stay masked"
        );
    }

    #[test]
    fn switch_cooldown_masks_sidegrades_until_an_upgrade_or_timeout() {
        let base = (32u16, 32u16);
        let mut unit = friendly(1, (32, 32), Bucket::Tank);
        unit.target_id = Some(100);
        unit.assigned_frame = Some(10);
        let enemies = [
            enemy(100, (36, 32), Bucket::Tank, 3.0, true),
            enemy(101, (36, 34), Bucket::Tank, 3.0, true),
            enemy(102, (36, 30), Bucket::Artillery, 5.0, true),
        ];
        let masked = |frame: u32, unit: &FriendlyUnit| {
            let encoded = build_observation(frame, base, 1.0, &[unit.clone()], &enemies, 3);
            (
                encoded.action_mask[1],
                encoded.action_mask[2],
                encoded.action_mask[3],
            )
        };
        let (current, sidegrade, upgrade) = masked(20, &unit);
        assert!(current);
        assert!(!sidegrade, "equal-threat switch is locked for 3 seconds");
        assert!(upgrade, "a >=1.5x threat upgrade is allowed at once");
        assert_eq!(masked(55, &unit).1, true, "lock expires after 45 frames");

        // Once the current target is no longer legal, any legal target is open.
        let mut outside = enemies.clone();
        outside[0].in_zone = false;
        let encoded = build_observation(20, base, 1.0, &[unit], &outside, 3);
        assert!(!encoded.action_mask[1]);
        assert!(encoded.action_mask[2]);
    }

    #[test]
    fn inference_is_repeatable_from_the_same_bits() {
        let encoded = build_observation(
            60,
            (32, 32),
            2.0 / 3.0,
            &[
                friendly(1, (34, 33), Bucket::Tank),
                friendly(2, (31, 30), Bucket::Artillery),
            ],
            &[
                enemy(100, (38, 34), Bucket::Tank, 2.6, true),
                enemy(101, (41, 30), Bucket::Artillery, 4.5, true),
            ],
            2,
        );
        let hidden = [0.0f32; D];
        let first = forward(
            &encoded.friendly,
            &encoded.enemy,
            &encoded.friendly_mask,
            &encoded.enemy_mask,
            &encoded.global,
            &encoded.action_mask,
            &hidden,
        );
        let second = forward(
            &encoded.friendly,
            &encoded.enemy,
            &encoded.friendly_mask,
            &encoded.enemy_mask,
            &encoded.global,
            &encoded.action_mask,
            &hidden,
        );
        assert_eq!(first.actions, second.actions);
        assert_eq!(
            first.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            second
                .logits
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(
            first.hidden.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            second
                .hidden
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn neural_state_is_serialized_and_old_commander_json_still_loads() {
        use crate::sim::commander_state::CommanderState;
        let fresh = CommanderState::default();
        let mut json = serde_json::to_value(&fresh).unwrap();
        json.as_object_mut().unwrap().remove("neural");
        let old: CommanderState = serde_json::from_value(json).unwrap();
        assert_eq!(old, fresh, "old JSON without the neural field still loads");

        let mut state = CommanderState::default();
        state.neural.hidden = vec![0x3f80_0000; D];
        state.neural.targets = vec![(7, 100, 45)];
        state.neural.post = Some(42);
        state.neural.controlled = vec![7, 8];
        let encoded = serde_json::to_string(&state).unwrap();
        let restored: CommanderState = serde_json::from_str(&encoded).unwrap();
        assert_eq!(restored, state);
        assert_eq!(restored.neural.hidden.len(), D);
    }

    #[test]
    fn a_commander_think_takes_over_local_defenders_only_when_switched_on() {
        use super::super::{Dice, think};
        use crate::rules::ruleset::RuleSet;
        use crate::rules::vera_ai::BrainTuning;
        use crate::sim::arena_fixture::{clear_ground_ini, rival_arena};
        use crate::sim::commander_state::CommanderState;

        let rules = RuleSet::from_ini(&clear_ground_ini(
            "[Countries]\n0=Americans\n1=Russians\n\
             [VehicleTypes]\n0=TANK\n\
             [TANK]\nStrength=300\nCost=700\nSight=8\nSpeed=6\nOwner=Americans,Russians\n\
             Primary=Gun\n\
             [Gun]\nDamage=50\nROF=30\nRange=5\nWarhead=AP\nProjectile=SHELL\n\
             [SHELL]\nAG=yes\n\
             [Warheads]\n0=AP\n\
             [AP]\nVerses=100%,100%,100%,100%,100%,100%,100%,100%,100%,100%,100%\n",
        ))
        .unwrap();
        let mut sim = rival_arena(&rules, 123);
        sim.intern_rule_type_ids(&rules);
        sim.resolve_type_handles(&rules);
        let owner = sim.interner().get("Russians").unwrap();
        sim.houses_mut_for_test()
            .get_mut(&owner)
            .unwrap()
            .set_base_center_for_test(Some((16, 16)));
        let own = sim
            .spawn_object("TANK", "Russians", 14, 16, 0, &rules)
            .unwrap();
        sim.spawn_object("TANK", "Americans", 25, 16, 0, &rules)
            .unwrap();
        let profiles = model::Profiles::new(sim.interner(), &rules);

        let mut off = CommanderState::default();
        let off_groups = think(
            &sim,
            &rules,
            &profiles,
            &BrainTuning::default(),
            owner,
            &mut off,
            Dice::new(1),
            true,
        );
        assert!(off.neural.hidden.is_empty(), "off by default");
        assert!(
            !off_groups
                .iter()
                .flatten()
                .any(|g| matches!(g.payload, Command::Stop { .. })),
            "the default layer does not issue neural Stop orders"
        );

        let tuning = BrainTuning {
            neural_defense: true,
            ..BrainTuning::default()
        };
        let mut on = CommanderState::default();
        let groups = think(
            &sim,
            &rules,
            &profiles,
            &tuning,
            owner,
            &mut on,
            Dice::new(1),
            true,
        );
        assert_eq!(on.neural.hidden.len(), D, "recurrent state was recorded");
        let own_orders: Vec<&Command> = groups
            .iter()
            .flatten()
            .map(|envelope| &envelope.payload)
            .filter(|command| {
                matches!(
                    command,
                    Command::Attack { attacker_id, .. } if *attacker_id == own
                ) || matches!(
                    command,
                    Command::Move { entity_id, .. } | Command::Stop { entity_id }
                        if *entity_id == own
                )
            })
            .collect();
        assert!(
            !own_orders.is_empty(),
            "the neural layer ordered the defender"
        );

        // The same state and inputs produce the same recurrent bits.
        let mut replay = on.clone();
        think(
            &sim,
            &rules,
            &profiles,
            &tuning,
            owner,
            &mut replay,
            Dice::new(1),
            true,
        );
        let mut again = on.clone();
        think(
            &sim,
            &rules,
            &profiles,
            &tuning,
            owner,
            &mut again,
            Dice::new(1),
            true,
        );
        assert_eq!(replay.neural, again.neural);
    }

    #[test]
    fn a_human_radar_building_runs_the_neural_command_post() {
        use crate::rules::ruleset::RuleSet;
        use crate::sim::arena_fixture::{clear_ground_ini, rival_arena};
        use crate::sim::world::FrameEffects;

        let rules = RuleSet::from_ini(&clear_ground_ini(
            "[Countries]\n0=Americans\n1=Russians\n\
             [BuildingTypes]\n0=RADAR\n\
             [RADAR]\nStrength=500\nCost=500\nRadar=yes\nOwner=Americans,Russians\nFoundation=2x2\n\
             [VehicleTypes]\n0=TANK\n\
             [TANK]\nStrength=300\nCost=700\nSight=8\nSpeed=6\nOwner=Americans,Russians\n\
             Primary=Gun\n\
             [Gun]\nDamage=50\nROF=30\nRange=5\nWarhead=AP\nProjectile=SHELL\n\
             [SHELL]\nAG=yes\n\
             [Warheads]\n0=AP\n\
             [AP]\nVerses=100%,100%,100%,100%,100%,100%,100%,100%,100%,100%,100%\n",
        ))
        .unwrap();
        let setup = |with_radar: bool| {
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
            if with_radar {
                sim.spawn_object("RADAR", "Russians", 18, 16, 0, &rules)
                    .unwrap();
            }
            sim.spawn_object("TANK", "Russians", 14, 16, 0, &rules)
                .unwrap();
            sim.spawn_object("TANK", "Americans", 25, 16, 0, &rules)
                .unwrap();
            (sim, owner)
        };

        let (mut off, owner) = setup(false);
        run_player_posts(&mut off, &rules, &mut FrameEffects::default());
        assert!(
            off.houses()[&owner].neural_post().hidden.is_empty(),
            "without a radar building the human house is untouched"
        );

        let (mut on, owner) = setup(true);
        run_player_posts(&mut on, &rules, &mut FrameEffects::default());
        assert_eq!(
            on.houses()[&owner].neural_post().hidden.len(),
            D,
            "radar building activates the player neural post"
        );
        assert_eq!(on.houses()[&owner].neural_post().next_think, 30);
        let first = on.houses()[&owner].neural_post().clone();
        assert!(
            first.controlled.len() == 1,
            "the controlled defender is recorded for the link lines"
        );
        assert!(first.post.is_some(), "the radar post is recorded");
        run_player_posts(&mut on, &rules, &mut FrameEffects::default());
        assert_eq!(
            on.houses()[&owner].neural_post(),
            &first,
            "the post waits for its next think frame"
        );
        on.session_mut_for_test().set_binary_frame_for_test(30);
        run_player_posts(&mut on, &rules, &mut FrameEffects::default());
        assert_eq!(on.houses()[&owner].neural_post().next_think, 60);
    }

    #[test]
    fn a_human_post_answers_an_outlying_attack_outside_the_base_warning_radius() {
        use crate::rules::ruleset::RuleSet;
        use crate::sim::arena_fixture::{clear_ground_ini, rival_arena_with_size};
        use crate::sim::world::FrameEffects;

        let rules = RuleSet::from_ini(&clear_ground_ini(
            "[Countries]\n0=Americans\n1=Russians\n\
             [BuildingTypes]\n0=RADAR\n\
             [RADAR]\nStrength=500\nCost=500\nRadar=yes\nOwner=Americans,Russians\nFoundation=2x2\n\
             [VehicleTypes]\n0=TANK\n\
             [TANK]\nStrength=300\nCost=700\nSight=8\nSpeed=6\nOwner=Americans,Russians\n\
             Primary=Gun\n\
             [Gun]\nDamage=50\nROF=30\nRange=5\nWarhead=AP\nProjectile=SHELL\n\
             [SHELL]\nAG=yes\n\
             [Warheads]\n0=AP\n\
             [AP]\nVerses=100%,100%,100%,100%,100%,100%,100%,100%,100%,100%,100%\n",
        ))
        .unwrap();
        let mut sim = rival_arena_with_size(&rules, 123, 64);
        sim.intern_rule_type_ids(&rules);
        sim.resolve_type_handles(&rules);
        let owner = sim.interner().get("Russians").unwrap();
        {
            let house = sim.houses_mut_for_test().get_mut(&owner).unwrap();
            house.set_is_human_for_test(true);
            house.set_player_control_for_test(true);
            house.set_base_center_for_test(Some((16, 16)));
        }
        // Outlying radar at (44, 20), enemy at (58, 20): 42 cells from the
        // base centre (outside 24) but 14 from the outlying building.
        sim.spawn_object("RADAR", "Russians", 44, 20, 0, &rules)
            .unwrap();
        sim.spawn_object("TANK", "Russians", 42, 20, 0, &rules)
            .unwrap();
        sim.spawn_object("TANK", "Americans", 58, 20, 0, &rules)
            .unwrap();

        run_player_posts(&mut sim, &rules, &mut FrameEffects::default());
        assert_eq!(
            sim.houses()[&owner].neural_post().hidden.len(),
            D,
            "an attack on an outlying building activates the post"
        );
        assert_eq!(sim.houses()[&owner].neural_post().next_think, 30);
    }

    #[test]
    fn the_awacs_command_helicopter_is_a_player_command_post() {
        use crate::rules::ruleset::RuleSet;
        use crate::sim::arena_fixture::{clear_ground_ini, rival_arena};
        use crate::sim::world::FrameEffects;

        let rules = RuleSet::from_ini(&clear_ground_ini(
            "[Countries]\n0=Americans\n1=Russians\n\
             [VehicleTypes]\n0=AWACS\n1=TANK\n\
             [AWACS]\nStrength=240\nCost=1500\nSight=12\nSpeed=11\nOwner=Americans,Russians\nUIName=NAME:AWACS\n\
             [TANK]\nStrength=300\nCost=700\nSight=8\nSpeed=6\nOwner=Americans,Russians\n\
             Primary=Gun\n\
             [Gun]\nDamage=50\nROF=30\nRange=5\nWarhead=AP\nProjectile=SHELL\n\
             [SHELL]\nAG=yes\n\
             [Warheads]\n0=AP\n\
             [AP]\nVerses=100%,100%,100%,100%,100%,100%,100%,100%,100%,100%,100%\n",
        ))
        .unwrap();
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
        let awacs = sim
            .spawn_object("AWACS", "Russians", 17, 16, 0, &rules)
            .unwrap();
        let def_tank = sim
            .spawn_object("TANK", "Russians", 14, 16, 0, &rules)
            .unwrap();
        let enemy_tank = sim
            .spawn_object("TANK", "Americans", 25, 16, 0, &rules)
            .unwrap();

        run_player_posts(&mut sim, &rules, &mut FrameEffects::default());
        let state = sim.houses()[&owner].neural_post();
        assert_eq!(state.post, Some(awacs));
        assert_eq!(state.hidden.len(), D);
        assert_eq!(state.controlled, vec![def_tank]);
        assert_eq!(
            sim.entities().attack_target_of(def_tank),
            Some(crate::sim::combat::TargetKind::Entity(enemy_tank)),
            "the controlled defender actually received an attack order"
        );
    }

    #[test]
    fn the_awacs_is_itself_a_protected_anchor_and_controlled_units_stay_attached() {
        use crate::rules::ruleset::RuleSet;
        use crate::sim::arena_fixture::{clear_ground_ini, rival_arena_with_size};
        use crate::sim::world::FrameEffects;

        let rules = RuleSet::from_ini(&clear_ground_ini(
            "[Countries]\n0=Americans\n1=Russians\n\
             [VehicleTypes]\n0=AWACS\n1=TANK\n\
             [AWACS]\nStrength=240\nCost=1500\nSight=12\nSpeed=11\nOwner=Americans,Russians\nUIName=NAME:AWACS\n\
             [TANK]\nStrength=300\nCost=700\nSight=8\nSpeed=6\nOwner=Americans,Russians\n\
             Primary=Gun\n\
             [Gun]\nDamage=50\nROF=30\nRange=5\nWarhead=AP\nProjectile=SHELL\n\
             [SHELL]\nAG=yes\n\
             [Warheads]\n0=AP\n\
             [AP]\nVerses=100%,100%,100%,100%,100%,100%,100%,100%,100%,100%,100%\n",
        ))
        .unwrap();
        let mut sim = rival_arena_with_size(&rules, 123, 64);
        sim.intern_rule_type_ids(&rules);
        sim.resolve_type_handles(&rules);
        let owner = sim.interner().get("Russians").unwrap();
        {
            let house = sim.houses_mut_for_test().get_mut(&owner).unwrap();
            house.set_is_human_for_test(true);
            house.set_player_control_for_test(true);
            house.set_base_center_for_test(Some((16, 16)));
        }
        // Nothing but the AWACS is near this enemy: base is 28 cells away
        // and the tank 26 cells away, both outside 24.
        sim.spawn_object("AWACS", "Russians", 30, 16, 0, &rules)
            .unwrap();
        let tank = sim
            .spawn_object("TANK", "Russians", 18, 16, 0, &rules)
            .unwrap();
        sim.spawn_object("TANK", "Americans", 44, 16, 0, &rules)
            .unwrap();

        run_player_posts(&mut sim, &rules, &mut FrameEffects::default());
        let state = sim.houses()[&owner].neural_post();
        assert_eq!(state.hidden.len(), D, "the AWACS anchors the defence");
        assert_eq!(state.controlled, vec![tank]);

        // Once controlled, a defender stays attached even after chasing
        // beyond the 40-cell selection leash, until the threat ends.
        let far = 58;
        let entity = sim.entities_mut_for_test().get_mut(tank).unwrap();
        entity.position.set_rx_for_test(far);
        entity.position.set_ry_for_test(16);
        sim.session_mut_for_test().set_binary_frame_for_test(30);
        run_player_posts(&mut sim, &rules, &mut FrameEffects::default());
        let state = sim.houses()[&owner].neural_post();
        assert_eq!(state.hidden.len(), D);
        assert_eq!(state.controlled, vec![tank]);
    }

    #[test]
    fn a_chasing_defender_is_released_and_recalled_when_the_threat_ends() {
        use crate::rules::ruleset::RuleSet;
        use crate::sim::arena_fixture::{clear_ground_ini, rival_arena_with_size};
        use crate::sim::world::FrameEffects;

        let rules = RuleSet::from_ini(&clear_ground_ini(
            "[Countries]\n0=Americans\n1=Russians\n\
             [VehicleTypes]\n0=AWACS\n1=TANK\n\
             [AWACS]\nStrength=240\nCost=1500\nSight=12\nSpeed=11\nOwner=Americans,Russians\nUIName=NAME:AWACS\n\
             [TANK]\nStrength=300\nCost=700\nSight=8\nSpeed=6\nOwner=Americans,Russians\n\
             Primary=Gun\n\
             [Gun]\nDamage=50\nROF=30\nRange=5\nWarhead=AP\nProjectile=SHELL\n\
             [SHELL]\nAG=yes\n\
             [Warheads]\n0=AP\n\
             [AP]\nVerses=100%,100%,100%,100%,100%,100%,100%,100%,100%,100%,100%\n",
        ))
        .unwrap();
        let mut sim = rival_arena_with_size(&rules, 123, 96);
        sim.intern_rule_type_ids(&rules);
        sim.resolve_type_handles(&rules);
        let owner = sim.interner().get("Russians").unwrap();
        {
            let house = sim.houses_mut_for_test().get_mut(&owner).unwrap();
            house.set_is_human_for_test(true);
            house.set_player_control_for_test(true);
            house.set_base_center_for_test(Some((16, 16)));
        }
        sim.spawn_object("AWACS", "Russians", 17, 16, 0, &rules)
            .unwrap();
        let tank = sim
            .spawn_object("TANK", "Russians", 14, 16, 0, &rules)
            .unwrap();
        let enemy = sim
            .spawn_object("TANK", "Americans", 25, 16, 0, &rules)
            .unwrap();

        run_player_posts(&mut sim, &rules, &mut FrameEffects::default());
        assert_eq!(sim.houses()[&owner].neural_post().controlled, vec![tank]);

        // The defender chases a fleeing enemy far from the AWACS and the
        // base. The enemy is close only to that controlled defender, so the
        // chase itself must not keep the post anchored on it.
        for (id, x) in [(tank, 50u16), (enemy, 60u16)] {
            let entity = sim.entities_mut_for_test().get_mut(id).unwrap();
            entity.position.set_rx_for_test(x);
            entity.position.set_ry_for_test(16);
        }
        sim.session_mut_for_test().set_binary_frame_for_test(30);
        run_player_posts(&mut sim, &rules, &mut FrameEffects::default());
        let state = sim.houses()[&owner].neural_post();
        assert!(
            state.controlled.is_empty() && state.hidden.is_empty(),
            "the far chase is no longer a base threat"
        );
        assert_eq!(
            sim.entities().attack_target_of(tank),
            None,
            "the old Attack order was released"
        );
        let mission = sim.entities().mission(tank).expect("live defender");
        assert_eq!(
            mission.queued(),
            crate::sim::mission::MissionId::from_known(MissionType::Move),
            "the defender received a move back toward the base"
        );
    }

    #[test]
    fn human_radar_post_infantry_defenders_attack_visible_enemy() {
        use crate::rules::ruleset::RuleSet;
        use crate::sim::arena_fixture::{clear_ground_ini, rival_arena_with_size};
        use crate::sim::world::FrameEffects;
        let rules = RuleSet::from_ini(&clear_ground_ini(
            "[Countries]\n0=Americans\n1=Russians\n\
             [VehicleTypes]\n0=AWACS\n\
             [AWACS]\nStrength=240\nCost=1500\nSight=12\nSpeed=11\nOwner=Americans,Russians\nUIName=NAME:AWACS\n\
             [BuildingTypes]\n0=RADAR\n\
             [RADAR]\nStrength=500\nCost=500\nRadar=yes\nOwner=Americans,Russians\nFoundation=2x2\n\
             [InfantryTypes]\n0=GI\n\
             [GI]\nStrength=125\nCost=200\nSight=5\nSpeed=4\nOwner=Americans,Russians\n\
             Primary=M60\n\
             [M60]\nDamage=15\nROF=20\nRange=4\nWarhead=SA\nProjectile=INVISIBLE\n\
             [Warheads]\n0=SA\n\
             [SA]\nVerses=100%,100%,100%,100%,100%,100%,100%,100%,100%,100%,100%\n",
        ))
        .unwrap();
        let mut sim = rival_arena_with_size(&rules, 123, 64);
        sim.intern_rule_type_ids(&rules);
        sim.resolve_type_handles(&rules);
        let owner = sim.interner().get("Russians").unwrap();
        {
            let house = sim.houses_mut_for_test().get_mut(&owner).unwrap();
            house.set_is_human_for_test(true);
            house.set_player_control_for_test(true);
            house.set_base_center_for_test(Some((16, 16)));
        }
        sim.spawn_object("AWACS", "Russians", 17, 16, 0, &rules)
            .unwrap();
        let a = sim
            .spawn_object("GI", "Russians", 14, 16, 0, &rules)
            .unwrap();
        let b = sim
            .spawn_object("GI", "Russians", 15, 16, 0, &rules)
            .unwrap();
        for (x, y) in [(22, 18), (23, 17), (22, 17), (24, 16)] {
            sim.spawn_object("GI", "Americans", x, y, 0, &rules)
                .unwrap();
        }
        sim.spawn_object("RADAR", "Russians", 18, 16, 0, &rules)
            .unwrap();
        run_player_posts(&mut sim, &rules, &mut FrameEffects::default());
        let state = sim.houses()[&owner].neural_post();
        assert_eq!(state.controlled, vec![a, b]);
        for id in [a, b] {
            assert!(
                sim.entities().attack_target_of(id).is_some(),
                "infantry defender {id} was ordered to attack"
            );
            assert_ne!(
                sim.entities().mission(id).map(|mission| mission.current()),
                Some(crate::sim::mission::MissionId::from_known(
                    MissionType::Stop
                )),
                "a controlled defender is never frozen with Stop"
            );
        }
    }

    #[test]
    fn clicking_the_command_post_toggles_manual_defenders() {
        use crate::rules::ruleset::RuleSet;
        use crate::sim::arena_fixture::{clear_ground_ini, rival_arena};
        use crate::sim::world::FrameEffects;

        let rules = RuleSet::from_ini(&clear_ground_ini(
            "[Countries]\n0=Americans\n1=Russians\n\
             [VehicleTypes]\n0=AWACS\n1=TANK\n\
             [AWACS]\nStrength=240\nCost=1500\nSight=12\nSpeed=11\nOwner=Americans,Russians\nUIName=NAME:AWACS\n\
             [TANK]\nStrength=300\nCost=700\nSight=8\nSpeed=6\nOwner=Americans,Russians\n\
             Primary=Gun\n\
             [Gun]\nDamage=50\nROF=30\nRange=5\nWarhead=AP\nProjectile=SHELL\n\
             [SHELL]\nAG=yes\n\
             [Warheads]\n0=AP\n\
             [AP]\nVerses=100%,100%,100%,100%,100%,100%,100%,100%,100%,100%,100%\n",
        ))
        .unwrap();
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
        let awacs = sim
            .spawn_object("AWACS", "Russians", 17, 16, 0, &rules)
            .unwrap();
        let tank_a = sim
            .spawn_object("TANK", "Russians", 14, 16, 0, &rules)
            .unwrap();
        let tank_b = sim
            .spawn_object("TANK", "Russians", 15, 16, 0, &rules)
            .unwrap();
        sim.spawn_object("TANK", "Americans", 25, 16, 0, &rules)
            .unwrap();

        let assign = Command::NeuralAssign {
            post_id: awacs,
            unit_ids: vec![tank_a],
        };
        assert!(sim.apply_command("Russians", &assign, Some(&rules)));
        assert_eq!(sim.houses()[&owner].neural_post().manual, vec![tank_a]);
        run_player_posts(&mut sim, &rules, &mut FrameEffects::default());
        assert_eq!(
            sim.houses()[&owner].neural_post().controlled,
            vec![tank_a],
            "only the manually assigned defender is taken over"
        );

        // Clicking the post again with the same unit toggles it back out;
        // an empty manual roster returns to automatic control.
        assert!(sim.apply_command("Russians", &assign, Some(&rules)));
        assert!(sim.houses()[&owner].neural_post().manual.is_empty());
        sim.session_mut_for_test().set_binary_frame_for_test(30);
        run_player_posts(&mut sim, &rules, &mut FrameEffects::default());
        let controlled = &sim.houses()[&owner].neural_post().controlled;
        assert!(controlled.contains(&tank_a));
        assert!(controlled.contains(&tank_b));
    }
}
