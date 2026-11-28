use std::fs;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

use serde_json::{Value, json};

const PATH: &str = "cost_weights.json";
const PROBE_REF: &str = "probe_ref_us";

static SPEED: AtomicU32 = AtomicU32::new(0x3f80_0000); // 1.0

fn load() -> Value {
    fs::read_to_string(PATH)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or(json!({}))
}

fn weights() -> &'static Value {
    static WEIGHTS: OnceLock<Value> = OnceLock::new();
    return WEIGHTS.get_or_init(load);
}

pub fn set_probe_ref(us: f32) {
    set(PROBE_REF, &[us]);
}

pub fn set_speed(speed: f32) {
    SPEED.store(speed.to_bits(), Relaxed);
}

pub fn eval(name: &str, features: &[f32]) -> f32 {
    let w = weights().get(name).and_then(|v| v.as_array());
    let base: f32 = features
        .iter()
        .enumerate()
        .map(|(i, f)| {
            let wi = w
                .and_then(|w| w.get(i))
                .and_then(|x| x.as_f64())
                .unwrap_or(1.0);
            wi as f32 * f
        })
        .sum();
    return f32::from_bits(SPEED.load(Relaxed)) * base;
}

pub fn fixed(name: &str, n_features: usize) -> f32 {
    let w = weights()
        .get(name)
        .and_then(|v| v.get(n_features))
        .and_then(|x| x.as_f64());
    return f32::from_bits(SPEED.load(Relaxed)) * w.unwrap_or(0.0) as f32;
}

pub fn set(name: &str, w: &[f32]) {
    let mut all = load();
    all[name] = json!(w);
    fs::write(PATH, serde_json::to_string_pretty(&all).unwrap()).unwrap();
}
