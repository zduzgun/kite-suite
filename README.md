# KITE Suite

**Reproducing the paper?** Start with [Standard Apex 1.0.0-alpha.5.standalone.1](benchmarks/apex-1.0.0-alpha.5.standalone.1/) for the known-pocket benchmark. [Apex and Apex+ archive builds](benchmarks/apex-1.0.0-alpha.5.standalone.1/replay/) use prepared inputs. The original [alpha.4 component](apex/) remains available.

Open-source tools for protein-ligand docking, pose selection and molecular visualization. Each directory is an independent source project. Run build commands from the component directory. Clone the suite with `git clone https://github.com/zduzgun/kite-suite.git`.

| Project | What it does | Where to start |
| --- | --- | --- |
| [Apex study source](benchmarks/apex-1.0.0-alpha.5.standalone.1/) | Known-pocket F_Bench, three seeds and engine subsets | [Build and verify](benchmarks/apex-1.0.0-alpha.5.standalone.1/README.md) |
| [KITE Apex and Apex+](apex/) | Pool poses from several search methods and rank them with CNNs | [Build and prepare models](apex/README.md) |
| [KITE Studio](studio/) | Visualize structures, control docking runs and inspect trajectories on desktop or web | [Desktop and web setup](studio/README.md) |
| [KITE Affinity family](https://github.com/zduzgun/kite-affinity-fast) | Rescore existing poses or combine docking and affinity prediction | [Five command-line programs](https://github.com/zduzgun/kite-affinity-fast/blob/main/FAMILY.md) |
| [KITE](kite/) | Genetic search and ChemPLP scoring | [Python and Rust](kite/README.md) |
| [KITE2](kite2/) | Boltz-based docking and scoring | [Python setup](kite2/README.md) |
| [KITE3](kite3/) | Conformer search and pose selection | [Launcher and Rust engines](kite3/README.md) |
| [KITE Judge](kite-judge/) | Pose scoring, ranking and evaluation | [Scoring code](kite-judge/README.md) |
| [F_Bench](f-bench/) and [SP_Bench](sp-bench/) | Benchmark preparation and validation scripts | Supply input collections separately |
| [Web](web/) | Routing and site templates for KITE Studio | [Local build](web/README.md) |

## Which version should I use?

Use this repository to inspect, build or modify the software. The [Apex benchmark](https://github.com/zduzgun/kite-apex-benchmark) contains analysis scripts and a versioned numerical supplement. The [data record](https://doi.org/10.5281/zenodo.25252652) and [historical executable archive](https://doi.org/10.5281/zenodo.25163148) document the study. Both records are open. The software record grants Apache-2.0 for author-controlled KITE code and binaries, including files with older academic-use notices. Dependencies, weights and data keep their own terms. See the [public replay guide](https://github.com/zduzgun/kite-apex-benchmark/blob/main/PUBLIC-REPLAY.md). The public source snapshot has its own build configuration and external model loaders. It does not establish bitwise identity with the study binaries.

[Source revisions](SOURCES.md) identify the snapshots. The source distribution excludes private project logs, deployment settings, original benchmark collections and historical installers. Some research scripts and regression tests require external software, cohort files or archived traces. Adjust example paths for your system.

## License

The author's code is available under the [Apache License 2.0](LICENSE) for academic and commercial use. Keep the [notices](NOTICE) and component-specific licenses. See [Apex licensing](apex/LICENSING.md), [LGPL rebuilding instructions](apex/RELINKING.md) and [Studio notices](studio/THIRD_PARTY_NOTICES.md). Third-party code, model weights, input data and trademarks have their own terms.
