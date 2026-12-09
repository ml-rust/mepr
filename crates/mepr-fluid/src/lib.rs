//! Pressurized pipe network Global Gradient Algorithm (Todini-Pilati / EPANET 2.2 parity with
//! Hazen-Williams and Darcy-Weisbach/Swamee-Jain friction) on `numr::Runtime`, plus
//! equal-friction and static-regain HVAC duct sizing, and domestic water plumbing tree sizing.

#![forbid(unsafe_code)]

pub mod duct;
pub mod error;
pub mod hydraulics;
pub mod network;
pub mod plumbing;
pub mod solver;

pub use duct::{
    DEFAULT_STATIC_REGAIN_FACTOR, DuctLossResult, DuctSectionId, DuctShape, DuctSizingMethod,
    DuctSizingResult, DuctTreeConfig, DuctTreeSection, DuctTreeSolution,
    GALVANIZED_STEEL_ROUGHNESS_M, STANDARD_DUCT_INCREMENT_25MM_M, STANDARD_DUCT_INCREMENT_50MM_M,
    SizedDuctSection, StaticRegainResult, StaticRegainSection, duct_pressure_loss,
    size_duct_equal_friction, size_duct_run_static_regain, size_duct_static_regain, size_duct_tree,
    size_rectangular_duct_equal_friction,
};
pub use error::{FluidError, Result};
pub use hydraulics::{
    DEFAULT_FLOW_REGULARIZATION_M3_S, GRAVITY_M_S2, darcy_weisbach_friction,
    darcy_weisbach_headloss, hazen_williams_headloss, link_headloss_and_deriv,
};
pub use network::{
    FrictionFormula, Link, LinkId, LinkKind, Node, NodeId, NodeKind, PipeNetwork, PumpCurve,
};
pub use plumbing::{
    BoreSelection, DemandTable, FixtureDemandCurve, GPM_TO_M3_S, NOMINAL_BORES_MM,
    PlumbingSizingConfig, PlumbingTreeNode, PlumbingTreeReport, PlumbingViolation,
    SizedPlumbingSegment, fixture_units_to_flow_m3_s, select_nominal_bore_dn, size_plumbing_tree,
    size_plumbing_tree_cpu,
};
pub use solver::{
    FluidProperties, GgaConfig, NetworkSolution, solve_pipe_network, solve_pipe_network_cpu,
};
