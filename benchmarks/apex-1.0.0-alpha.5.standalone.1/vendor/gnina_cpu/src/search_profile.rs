//! Sampled wall-clock timers for a dedicated, non-production diagnostic build.
use std::{cell::Cell, fmt::Write, sync::Mutex, time::Instant};

#[repr(usize)]
#[derive(Clone, Copy)]
pub(crate) enum Region {
    BfgsStage1,
    BfgsStage2,
    BfgsRefinement,
    GridGradient,
    GridInterGradient,
    LigandIntra,
    ForwardKinematics,
    BackwardDerivatives,
    GridEnergy,
    DirectGradient,
}
const NAMES: [&str; 10] = [
    "bfgs_stage1", "bfgs_stage2", "bfgs_refinement", "grid_gradient", "grid_inter_gradient",
    "ligand_intra", "forward_kinematics", "backward_derivatives", "grid_energy", "direct_gradient",
];
const N: usize = NAMES.len();

#[derive(Clone, Copy)]
struct Counter {
    calls: u64,
    samples: u64,
    nanos: u64,
}
impl Counter {
    const ZERO: Self = Self { calls: 0, samples: 0, nanos: 0 };
}

thread_local! {
    static LOCAL: [Cell<Counter>; N] = const { [const { Cell::new(Counter::ZERO) }; N] };
}
static TOTAL: Mutex<[Counter; N]> = Mutex::new([Counter::ZERO; N]);

#[inline]
pub(crate) fn measure<T>(region: Region, run: impl FnOnce() -> T) -> T {
    let interval = match region {
        Region::BfgsRefinement | Region::DirectGradient => 1,
        Region::BfgsStage1 | Region::BfgsStage2 | Region::GridEnergy => 16,
        _ => 64,
    };
    LOCAL.with(|slots| {
        let slot = &slots[region as usize];
        let mut value = slot.get();
        value.calls += 1;
        slot.set(value);
        if (value.calls - 1) % interval != 0 {
            return run();
        }
        let started = Instant::now();
        let result = run();
        let nanos = started.elapsed().as_nanos() as u64;
        let mut value = slot.get();
        value.samples += 1;
        value.nanos += nanos;
        slot.set(value);
        result
    })
}

pub(crate) fn flush_thread() {
    LOCAL.with(|slots| {
        let mut totals = TOTAL.lock().expect("profile totals");
        for (slot, total) in slots.iter().zip(totals.iter_mut()) {
            let value = slot.replace(Counter::ZERO);
            total.calls += value.calls;
            total.samples += value.samples;
            total.nanos += value.nanos;
        }
    });
}

/// Return aggregate measurements for the last diagnostic run and reset counters.
pub fn take_json() -> String {
    flush_thread();
    let mut total = TOTAL.lock().expect("profile totals");
    let mut json = String::from("{");
    for (i, (name, value)) in NAMES.into_iter().zip(total.iter()).enumerate() {
        if i > 0 { json.push(','); }
        let mean = if value.samples == 0 { 0.0 } else { value.nanos as f64 / value.samples as f64 };
        let seconds = mean * value.calls as f64 / 1e9;
        write!(json, "\"{name}\":{{\"calls\":{},\"samples\":{},\"sampled_seconds\":{},\"mean_ns\":{mean},\"estimated_thread_seconds\":{seconds}}}",
               value.calls, value.samples, value.nanos as f64 / 1e9).unwrap();
    }
    *total = [Counter::ZERO; N];
    json.push('}');
    json
}
