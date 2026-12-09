<div align="center">

# mepr

<h3>A pure-Rust MEP engineering library. Fast, accurate, and GPU-ready.</h3>

<p>
ASHRAE psychrometrics and building thermal loads, pipe and duct network hydraulics on <a href="https://github.com/ml-rust/numr">numr</a>, plus fire sprinkler sizing and pump checks.
</p>

<p>
  <a href="#crates"><strong>Crates</strong></a>
  ·
  <a href="#backends"><strong>Backends</strong></a>
  ·
  <a href="#quick-start"><strong>Example</strong></a>
  ·
  <a href="#building-from-source"><strong>Build</strong></a>
</p>

<p>
  <a href="https://discord.gg/jBhFk9kHPg">
    <img src="https://img.shields.io/discord/1453357769720594543?label=Discord&logo=discord&logoColor=white&color=5865F2" alt="Join the Discord">
  </a>
</p>

<p>
  <a href="https://github.com/ml-rust/mepr/actions/workflows/ci.yml">
    <img src="https://img.shields.io/github/actions/workflow/status/ml-rust/mepr/ci.yml?branch=main&label=ci" alt="CI status">
  </a>
  <a href="LICENSE">
    <img src="https://img.shields.io/github/license/ml-rust/mepr" alt="License">
  </a>
  <a href="https://github.com/ml-rust/mepr/stargazers">
    <img src="https://img.shields.io/github/stars/ml-rust/mepr?style=social" alt="GitHub stars">
  </a>
</p>

</div>

`mepr` is a pure-Rust mechanical, electrical, and plumbing (MEP) library for building HVAC, water, and fire-protection engineering tools without C or Fortran solver dependencies.

- Computes moist-air properties (saturation vapor pressure, humidity ratio, enthalpy, dew point, wet-bulb temperature, and density) in base SI units alongside JSON climate and design packs.
- Calculates steady-state heating/cooling loads, 24-hour ASHRAE Radiant Time Series (RTS) cooling profiles, solar irradiation, and OTTV/RTTV envelope thermal transfer checks.
- Solves pressurized pipe networks using the Global Gradient Algorithm across CPU, CUDA, or WebGPU via [numr](https://github.com/ml-rust/numr), sizes air ducts with equal-friction and static-regain methods, and sizes domestic water pipe trees from fixture units.
- Balances looped and tree fire sprinkler systems using config-driven hazard packs (NFPA 13, EN 12845, or custom JSON) with K-factor nozzle discharge, Hazen-Williams pipe losses, and supply curve checks.

Not supported yet:

- Computational fluid dynamics (CFD) airflow simulation.
- Dynamic multi-zone energy simulation across full annual weather years.
- Steam, two-phase refrigerant, and sanitary drainage gravity flow.

## Crates

| Crate | What it does |
| --- | --- |
| [`mepr-core`](crates/mepr-core) | Canonical SI types, ASHRAE psychrometrics, fluid/duct/pipe/envelope primitives, and JSON climate and design packs |
| [`mepr-thermal`](crates/mepr-thermal) | Steady-state heating/cooling loads, 24-hour ASHRAE RTS cooling profiles, solar gains, and OTTV/RTTV checks |
| [`mepr-fluid`](crates/mepr-fluid) | Global Gradient Algorithm pipe network solver on `numr` (Hazen-Williams and Darcy-Weisbach) plus equal-friction and static-regain duct sizing |
| [`mepr-fire`](crates/mepr-fire) | Config-driven NFPA 13 and EN 12845 remote-area fire sprinkler hydraulics, K-factor discharge, and supply curve checks |

## Backends

| Runtime | Feature | Precision | Notes |
| --- | --- | --- | --- |
| `CpuRuntime` | Default (`rayon`) or `--no-default-features` | `F64`, `F32` | Default backend; `F64` recommended for looped pipe network conditioning |
| `CudaRuntime` | `cuda` | `F64`, `F32` | NVIDIA GPUs via `numr/cuda` |
| `WgpuRuntime` | `wgpu` | `F32` | Vulkan, Metal, and DirectX 12 via `numr/wgpu` |

## Quick Start

Requires Rust 1.95 or newer.

Evaluate moist-air enthalpy and humidity ratio at standard atmospheric pressure, or solve a pressurized pipe network:

```rust
use mepr::core::{MoistAirState, STANDARD_ATMOSPHERIC_PA};
use mepr::fluid::{FrictionFormula, GgaConfig, LinkId, NodeId, PipeNetwork, solve_pipe_network_cpu};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let air = MoistAirState::from_db_rh(24.0, 0.50, STANDARD_ATMOSPHERIC_PA)?;
    println!("humidity ratio: {:.5} kg/kg", air.humidity_ratio);

    let mut net = PipeNetwork::new();
    net.add_reservoir(NodeId(1), 40.0)?;
    net.add_junction(NodeId(2), 5.0, 0.015)?;
    net.add_pipe(
        LinkId(1),
        NodeId(1),
        NodeId(2),
        120.0,
        0.10,
        1.5,
        FrictionFormula::HazenWilliams { c_factor: 130.0 },
    )?;

    let sol = solve_pipe_network_cpu(&net, &GgaConfig::default())?;
    println!("converged in {} iterations", sol.iterations);
    Ok(())
}
```

## Building from Source

```bash
git clone https://github.com/ml-rust/mepr.git
cd mepr
cargo nextest run --workspace
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
