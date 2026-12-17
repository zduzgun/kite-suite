fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let seed = args[0].parse().expect("seed");
    let runs = args[1].parse().expect("runs");
    for bytes in apex_ga::reference_run_seeds(seed, runs) {
        for byte in bytes { print!("{byte:02x}"); }
        println!();
    }
}
