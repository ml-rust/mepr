//! Integration smoke tests through the `mepr` facade crate.

use mepr::core::{FluidSpec, MoistAirState, STANDARD_ATMOSPHERIC_PA};
use mepr::duct::{GALVANIZED_STEEL_ROUGHNESS_M, size_duct_equal_friction};
use mepr::fire::{
    FireSolverConfig, HazardPack, SprinklerHead, SprinklerSystem, evaluate_supply_curve_cpu,
    solve_sprinkler_system_cpu,
};
use mepr::fluid::{FrictionFormula, LinkId, NodeId, PipeNetwork};
use mepr::thermal::{OttvConfig, ZoneEnvelope};

#[test]
fn mepr_facade_exposes_core_thermal_fluid_and_fire() -> Result<(), Box<dyn std::error::Error>> {
    let air = MoistAirState::from_db_rh(24.0, 0.50, STANDARD_ATMOSPHERIC_PA)?;
    assert!(air.humidity_ratio > 0.0);

    let fluid = FluidSpec::water_20c();
    assert!(fluid.density_kg_m3 > 990.0);

    let ottv_cfg = OttvConfig::temperate_reference()?;
    assert!(ottv_cfg.max_ottv > 0.0);
    let _empty_env: Option<ZoneEnvelope> = None;

    let pack = HazardPack::builtin_reference()?;
    let lh = pack.require_class("light_hazard")?.clone();

    let mut net = PipeNetwork::new();
    net.add_reservoir(NodeId(1), 0.0)?;
    net.add_junction(NodeId(2), 3.5, 0.0)?;
    net.add_pipe(
        LinkId(1),
        NodeId(1),
        NodeId(2),
        12.0,
        0.04,
        0.5,
        FrictionFormula::HazenWilliams { c_factor: 120.0 },
    )?;

    let sys = SprinklerSystem::new(
        net,
        NodeId(1),
        vec![SprinklerHead::new(NodeId(2), 80.0, 12.0, 0.5)?],
        lh,
    )?;
    let cfg = FireSolverConfig::default();
    let sol = solve_sprinkler_system_cpu(&sys, &cfg)?;
    let eval = evaluate_supply_curve_cpu(&sys, sol.required_supply_head_m + 1.0, &cfg)?;
    assert!(eval.passed);

    let duct = size_duct_equal_friction(
        0.5,
        1.0,
        Some(8.0),
        GALVANIZED_STEEL_ROUGHNESS_M,
        &FluidSpec::air_20c(),
    )?;
    assert!((duct.friction_rate_pa_per_m - 1.0).abs() < 1.0e-8);
    Ok(())
}
