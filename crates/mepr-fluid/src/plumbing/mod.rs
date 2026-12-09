//! Domestic water plumbing pipe-tree sizing: fixture-unit demand curves, nominal-bore selection,
//! and reservoir-rooted Global Gradient Algorithm pressure verification.

mod bore;
mod demand;
mod tree;
mod types;

pub use bore::{BoreSelection, NOMINAL_BORES_MM, select_nominal_bore_dn};
pub use demand::{
    DemandTable, EN_806_3_TABLE_L_S, FixtureDemandCurve, GPM_TO_M3_S, IPC_FLUSH_TANK_TABLE_GPM,
    IPC_FLUSH_VALVE_TABLE_GPM, fixture_units_to_flow_m3_s,
};
pub use tree::{size_plumbing_tree, size_plumbing_tree_cpu};
pub use types::{
    PlumbingSizingConfig, PlumbingTreeNode, PlumbingTreeReport, PlumbingViolation,
    SizedPlumbingSegment,
};
