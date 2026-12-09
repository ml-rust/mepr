//! Input, configuration, and report types for plumbing pipe-tree sizing.

use std::collections::BTreeMap;

use mepr_core::FluidSpec;
use numr::dtype::DType;

use super::demand::FixtureDemandCurve;
use crate::error::{FluidError, Result, check_finite, check_non_negative, check_positive};

/// One node in a domestic water distribution tree sized by [`super::size_plumbing_tree`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlumbingTreeNode {
    /// Unique node identifier within the tree.
    pub id: String,
    /// Upstream parent node identifier (`None` for the single supply root).
    pub parent_id: Option<String>,
    /// Node elevation above datum in meters.
    pub elevation_m: f64,
    /// Pipe length from the parent to this node in meters (`> 0` for non-root nodes, ignored for
    /// the root).
    pub pipe_length_m: f64,
    /// Sum of minor fitting loss coefficients `K` on the incoming segment (dimensionless, `>= 0`).
    pub minor_loss_k: f64,
    /// Fixture units attached directly at this node (WSFU or loading units, `>= 0`; must be
    /// `0` at the root, which is the supply).
    pub fixture_units: f64,
    /// Minimum required residual gauge pressure at this node in `Pa` (`None` uses
    /// [`PlumbingSizingConfig::default_min_pressure_pa`]).
    pub min_pressure_pa: Option<f64>,
}

/// Configuration for [`super::size_plumbing_tree`].
#[derive(Debug, Clone, PartialEq)]
pub struct PlumbingSizingConfig {
    /// Demand curve converting accumulated fixture units to design flow.
    pub curve: FixtureDemandCurve,
    /// Fixed total hydraulic head at the supply root in meters.
    pub supply_head_m: f64,
    /// Maximum allowable water velocity in `m/s` (`> 0`, default `2.0`).
    pub max_velocity_m_s: f64,
    /// Maximum allowable Darcy-Weisbach friction gradient in `Pa/m` (`> 0`, default `400.0`).
    pub max_friction_gradient_pa_per_m: f64,
    /// Absolute internal pipe roughness in meters (`>= 0`, default copper `1.5e-6`).
    pub roughness_m: f64,
    /// Default minimum residual gauge pressure at nodes in `Pa` (default `100_000.0`).
    pub default_min_pressure_pa: f64,
    /// Water properties (default [`FluidSpec::water_20c`]).
    pub fluid: FluidSpec,
    /// Solver float dtype (`DType::F64` or `DType::F32`).
    pub dtype: DType,
}

impl Default for PlumbingSizingConfig {
    fn default() -> Self {
        Self {
            curve: FixtureDemandCurve::IpcFlushTank,
            supply_head_m: 35.0,
            max_velocity_m_s: 2.0,
            max_friction_gradient_pa_per_m: 400.0,
            roughness_m: 1.5e-6,
            default_min_pressure_pa: 100_000.0,
            fluid: FluidSpec::water_20c(),
            dtype: DType::F64,
        }
    }
}

impl PlumbingSizingConfig {
    /// Validates limits, fluid properties, and dtype.
    pub fn validate(&self) -> Result<()> {
        check_finite(self.supply_head_m, "supply_head_m")?;
        check_positive(self.max_velocity_m_s, "max_velocity_m_s")?;
        check_positive(
            self.max_friction_gradient_pa_per_m,
            "max_friction_gradient_pa_per_m",
        )?;
        check_non_negative(self.roughness_m, "roughness_m")?;
        check_finite(self.default_min_pressure_pa, "default_min_pressure_pa")?;
        self.fluid.validate()?;
        if !matches!(self.dtype, DType::F64 | DType::F32) {
            return Err(FluidError::UnsupportedDType(self.dtype));
        }
        Ok(())
    }
}

/// Sized nominal bore and hydraulic performance of one tree segment.
#[derive(Debug, Clone, PartialEq)]
pub struct SizedPlumbingSegment {
    /// Downstream node identifier.
    pub node_id: String,
    /// Upstream parent node identifier.
    pub parent_id: String,
    /// Fixture units carried by this segment (own plus all downstream).
    pub cumulative_fixture_units: f64,
    /// Design flow derived from `cumulative_fixture_units` in `m^3/s`.
    pub design_flow_m3_s: f64,
    /// Selected nominal bore in millimeters.
    pub nominal_dn_mm: u16,
    /// Internal diameter in meters (nominal bore used as internal diameter).
    pub internal_diameter_m: f64,
    /// Solved mean velocity magnitude in `m/s`.
    pub velocity_m_s: f64,
    /// Darcy-Weisbach straight-pipe friction gradient at design flow in `Pa/m`.
    pub friction_gradient_pa_per_m: f64,
    /// Solved headloss across the segment in meters, including minor losses.
    pub headloss_m: f64,
}

/// Limit violation found while sizing a plumbing tree.
#[derive(Debug, Clone, PartialEq)]
pub enum PlumbingViolation {
    /// Largest standard bore still exceeds the velocity or gradient limit.
    Oversize {
        /// Downstream node of the segment.
        node_id: String,
        /// Design flow in `m^3/s`.
        design_flow_m3_s: f64,
        /// Largest bore tried in millimeters.
        nominal_dn_mm: u16,
    },
    /// Solved residual pressure is below the node requirement.
    LowPressure {
        /// Node identifier.
        node_id: String,
        /// Solved gauge pressure in `Pa`.
        pressure_pa: f64,
        /// Required gauge pressure in `Pa`.
        required_pa: f64,
    },
    /// Solved velocity exceeds the configured maximum.
    HighVelocity {
        /// Downstream node of the segment.
        node_id: String,
        /// Solved velocity magnitude in `m/s`.
        velocity_m_s: f64,
        /// Configured maximum in `m/s`.
        max_velocity_m_s: f64,
    },
}

/// Sizing result and balanced hydraulic report for a plumbing tree.
#[derive(Debug, Clone, PartialEq)]
pub struct PlumbingTreeReport {
    /// Total fixture units at the supply root.
    pub total_fixture_units: f64,
    /// Total design flow at the supply root in `m^3/s`.
    pub total_design_flow_m3_s: f64,
    /// Sized segments in input node order (root excluded).
    pub segments: Vec<SizedPlumbingSegment>,
    /// Solved gauge pressures in `Pa` keyed by node identifier.
    pub node_pressures_pa: BTreeMap<String, f64>,
    /// Minimum gauge pressure over non-root nodes in `Pa` (`0.0` for a root-only tree).
    pub min_pressure_pa: f64,
    /// Maximum solved velocity magnitude over all segments in `m/s`.
    pub max_velocity_m_s: f64,
    /// Final GGA maximum residual (meters of head and `m^3/s` of flow, as reported by the solver).
    pub max_residual: f64,
    /// `true` when `violations` is empty.
    pub passed: bool,
    /// Limit violations (empty when `passed`).
    pub violations: Vec<PlumbingViolation>,
}
