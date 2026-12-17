//! Device boundary for the product's CPU development build.

pub fn build(
    _receptor: &[[f64; 10]],
    _origin: [f64; 3],
    _step: [f64; 3],
    _dimensions: [usize; 3],
    _parameters: [f64; 4],
    _track: &str,
) -> Result<Vec<[f64; 5]>, String> {
    Err("CUDA grids are unavailable in this CPU development build".into())
}
