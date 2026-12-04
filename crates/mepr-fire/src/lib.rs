//! NFPA 13, EN 12845, and MS 1910 remote-area fire sprinkler loop and tree hydraulic solver
//! (K-factor nozzle discharge, Hazen-Williams pipe friction, pump duty-point verification).

#![forbid(unsafe_code)]

pub mod error;
pub mod hazard;
pub mod sprinkler;

pub use error::{FireError, Result};
pub use hazard::{HazardClassSpec, HazardPack};
pub use sprinkler::{
    FireSolverConfig, HeadResult, SprinklerHead, SprinklerSolution, SprinklerSystem,
    SupplyEvaluation, evaluate_supply_curve, evaluate_supply_curve_cpu, solve_sprinkler_system,
    solve_sprinkler_system_cpu,
};
