//! ASHRAE HVAC duct cross-section equivalents, pressure loss, equal-friction sizing, and
//! static-regain sizing.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::f64::consts::PI;
use std::fmt;

use mepr_core::FluidSpec;

use crate::error::{FluidError, Result, check_finite, check_non_negative, check_positive};
use crate::hydraulics::darcy_weisbach_friction;

/// Standard galvanized steel duct absolute wall roughness in meters (`0.09 mm`).
pub const GALVANIZED_STEEL_ROUGHNESS_M: f64 = 9.0e-5;

/// Default ASHRAE static-regain recovery factor (`0.75`).
pub const DEFAULT_STATIC_REGAIN_FACTOR: f64 = 0.75;

/// Standard sheet-metal duct sizing increment of `25 mm` (`0.025 m`).
pub const STANDARD_DUCT_INCREMENT_25MM_M: f64 = 0.025;

/// Standard sheet-metal duct sizing increment of `50 mm` (`0.050 m`).
pub const STANDARD_DUCT_INCREMENT_50MM_M: f64 = 0.050;

const HUEBSCHER_COEFF: f64 = 1.30;

/// Duct cross-section geometry in meters.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DuctShape {
    /// Circular round duct.
    Circular {
        /// Internal diameter in meters (`> 0`).
        diameter_m: f64,
    },
    /// Rectangular sheet-metal duct.
    Rectangular {
        /// Internal width in meters (`> 0`).
        width_m: f64,
        /// Internal height in meters (`> 0`).
        height_m: f64,
    },
}

impl DuctShape {
    /// Validates positive finite duct cross-section dimensions.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Circular { diameter_m } => check_positive(diameter_m, "diameter_m"),
            Self::Rectangular { width_m, height_m } => {
                check_positive(width_m, "width_m")?;
                check_positive(height_m, "height_m")
            }
        }
    }

    /// Returns internal cross-sectional flow area in `m^2`.
    pub fn area_m2(&self) -> Result<f64> {
        self.validate()?;
        Ok(match *self {
            Self::Circular { diameter_m } => PI * 0.25 * diameter_m * diameter_m,
            Self::Rectangular { width_m, height_m } => width_m * height_m,
        })
    }

    /// Returns true hydraulic diameter `4 * A / P` in meters.
    pub fn hydraulic_diameter_m(&self) -> Result<f64> {
        self.validate()?;
        Ok(match *self {
            Self::Circular { diameter_m } => diameter_m,
            Self::Rectangular { width_m, height_m } => {
                2.0 * width_m * height_m / (width_m + height_m)
            }
        })
    }

    /// Returns Huebscher circular equivalent diameter `d_e = 1.30 * (a*b)^0.625 / (a+b)^0.25` in
    /// meters for rectangular ducts, or `diameter_m` for circular ducts.
    pub fn equivalent_diameter_m(&self) -> Result<f64> {
        self.validate()?;
        Ok(match *self {
            Self::Circular { diameter_m } => diameter_m,
            Self::Rectangular { width_m, height_m } => {
                HUEBSCHER_COEFF * (width_m * height_m).powf(0.625) / (width_m + height_m).powf(0.25)
            }
        })
    }

    /// Solves Huebscher's equation for a rectangular duct with `width_m / height_m = aspect_ratio`
    /// matching circular equivalent diameter `eq_diameter_m`.
    pub fn rectangular_from_equivalent_diameter(
        eq_diameter_m: f64,
        aspect_ratio: f64,
    ) -> Result<Self> {
        check_positive(eq_diameter_m, "eq_diameter_m")?;
        check_positive(aspect_ratio, "aspect_ratio")?;
        let height_m = eq_diameter_m * (aspect_ratio + 1.0).powf(0.25)
            / (HUEBSCHER_COEFF * aspect_ratio.powf(0.625));
        let width_m = aspect_ratio * height_m;
        Ok(Self::Rectangular { width_m, height_m })
    }

    /// Rounds duct dimensions up to the next integer multiple of `increment_m` (e.g.
    /// [`STANDARD_DUCT_INCREMENT_25MM_M`] or [`STANDARD_DUCT_INCREMENT_50MM_M`]).
    pub fn round_up_to_increment(&self, increment_m: f64) -> Result<Self> {
        self.validate()?;
        check_positive(increment_m, "increment_m")?;
        let round_dim = |dim: f64| -> f64 {
            let steps = ((dim / increment_m) - 1.0e-12).ceil().max(1.0);
            steps * increment_m
        };
        Ok(match *self {
            Self::Circular { diameter_m } => Self::Circular {
                diameter_m: round_dim(diameter_m),
            },
            Self::Rectangular { width_m, height_m } => Self::Rectangular {
                width_m: round_dim(width_m),
                height_m: round_dim(height_m),
            },
        })
    }
}

/// Pressure loss breakdown for a straight duct segment with local fittings.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuctLossResult {
    /// Straight-duct wall friction pressure loss in pascals (`Pa`).
    pub friction_loss_pa: f64,
    /// Sum of local fitting pressure losses `sum(C_0) * P_v` in pascals (`Pa`).
    pub fitting_loss_pa: f64,
    /// Total section pressure loss `friction_loss_pa + fitting_loss_pa` in pascals (`Pa`).
    pub total_loss_pa: f64,
    /// Straight-duct friction gradient in `Pa/m`.
    pub friction_rate_pa_per_m: f64,
    /// Actual cross-sectional mean air velocity `Q / A` in `m/s`.
    pub velocity_m_s: f64,
    /// Dynamic velocity pressure `0.5 * rho * v^2` in pascals (`Pa`).
    pub velocity_pressure_pa: f64,
    /// Reynolds number based on hydraulic diameter and mean velocity.
    pub reynolds: f64,
    /// Colebrook-White Darcy-Weisbach friction factor based on equivalent diameter.
    pub friction_factor: f64,
}

/// Computes total pressure loss across a duct segment with straight Colebrook-White friction and
/// fitting local loss coefficients `C_0`.
pub fn duct_pressure_loss(
    shape: DuctShape,
    length_m: f64,
    airflow_m3_s: f64,
    roughness_m: f64,
    fitting_loss_coeffs: &[f64],
    fluid: &FluidSpec,
) -> Result<DuctLossResult> {
    shape.validate()?;
    check_non_negative(length_m, "length_m")?;
    check_non_negative(airflow_m3_s, "airflow_m3_s")?;
    check_non_negative(roughness_m, "roughness_m")?;
    fluid.validate()?;

    let mut sum_c0 = 0.0;
    for (idx, &c0) in fitting_loss_coeffs.iter().enumerate() {
        if !c0.is_finite() || c0 < 0.0 {
            check_non_negative(c0, &format!("fitting_loss_coeffs[{idx}]"))?;
        }
        sum_c0 += c0;
    }

    let d_eq = shape.equivalent_diameter_m()?;
    if roughness_m >= d_eq {
        return Err(FluidError::OutOfRange(format!(
            "roughness_m ({roughness_m}) must be < equivalent diameter ({d_eq})"
        )));
    }

    if airflow_m3_s == 0.0 {
        return Ok(DuctLossResult {
            friction_loss_pa: 0.0,
            fitting_loss_pa: 0.0,
            total_loss_pa: 0.0,
            friction_rate_pa_per_m: 0.0,
            velocity_m_s: 0.0,
            velocity_pressure_pa: 0.0,
            reynolds: 0.0,
            friction_factor: 0.0,
        });
    }

    let area_eq = PI * 0.25 * d_eq * d_eq;
    let v_eq = airflow_m3_s / area_eq;
    let re_eq = fluid.density_kg_m3 * v_eq * d_eq / fluid.dynamic_viscosity_pa_s;
    let f = darcy_weisbach_friction(re_eq, roughness_m / d_eq)?;
    let friction_rate_pa_per_m = f * 0.5 * fluid.density_kg_m3 * v_eq * v_eq / d_eq;
    let friction_loss_pa = friction_rate_pa_per_m * length_m;

    let area = shape.area_m2()?;
    let d_hyd = shape.hydraulic_diameter_m()?;
    let velocity_m_s = airflow_m3_s / area;
    let velocity_pressure_pa = 0.5 * fluid.density_kg_m3 * velocity_m_s * velocity_m_s;
    let fitting_loss_pa = sum_c0 * velocity_pressure_pa;
    let reynolds = fluid.density_kg_m3 * velocity_m_s * d_hyd / fluid.dynamic_viscosity_pa_s;

    Ok(DuctLossResult {
        friction_loss_pa,
        fitting_loss_pa,
        total_loss_pa: friction_loss_pa + fitting_loss_pa,
        friction_rate_pa_per_m,
        velocity_m_s,
        velocity_pressure_pa,
        reynolds,
        friction_factor: f,
    })
}

/// Output from equal-friction duct sizing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuctSizingResult {
    /// Sized circular or rectangular duct cross-section.
    pub shape: DuctShape,
    /// Circular equivalent diameter in meters.
    pub equivalent_diameter_m: f64,
    /// Mean air velocity in `m/s`.
    pub velocity_m_s: f64,
    /// Actual straight-duct friction rate in `Pa/m`.
    pub friction_rate_pa_per_m: f64,
    /// Dynamic velocity pressure in pascals (`Pa`).
    pub velocity_pressure_pa: f64,
    /// Reynolds number based on hydraulic diameter and mean velocity.
    pub reynolds: f64,
    /// Colebrook-White Darcy-Weisbach friction factor.
    pub friction_factor: f64,
    /// `true` if `max_velocity_m_s` governed the final size over the target friction rate.
    pub velocity_limited: bool,
}

/// Sizes a circular duct by the equal-friction method for `target_friction_rate_pa_per_m`,
/// enforcing an optional `max_velocity_m_s` ceiling.
pub fn size_duct_equal_friction(
    airflow_m3_s: f64,
    target_friction_rate_pa_per_m: f64,
    max_velocity_m_s: Option<f64>,
    roughness_m: f64,
    fluid: &FluidSpec,
) -> Result<DuctSizingResult> {
    size_equal_friction_inner(
        airflow_m3_s,
        target_friction_rate_pa_per_m,
        None,
        max_velocity_m_s,
        roughness_m,
        fluid,
    )
}

/// Sizes a rectangular duct with `width_m / height_m = aspect_ratio` by the equal-friction method
/// via Huebscher's equivalent diameter, enforcing an optional `max_velocity_m_s` ceiling.
pub fn size_rectangular_duct_equal_friction(
    airflow_m3_s: f64,
    target_friction_rate_pa_per_m: f64,
    aspect_ratio: f64,
    max_velocity_m_s: Option<f64>,
    roughness_m: f64,
    fluid: &FluidSpec,
) -> Result<DuctSizingResult> {
    check_positive(aspect_ratio, "aspect_ratio")?;
    size_equal_friction_inner(
        airflow_m3_s,
        target_friction_rate_pa_per_m,
        Some(aspect_ratio),
        max_velocity_m_s,
        roughness_m,
        fluid,
    )
}

fn size_equal_friction_inner(
    airflow_m3_s: f64,
    target_friction_rate_pa_per_m: f64,
    aspect_ratio: Option<f64>,
    max_velocity_m_s: Option<f64>,
    roughness_m: f64,
    fluid: &FluidSpec,
) -> Result<DuctSizingResult> {
    check_positive(airflow_m3_s, "airflow_m3_s")?;
    check_positive(
        target_friction_rate_pa_per_m,
        "target_friction_rate_pa_per_m",
    )?;
    check_non_negative(roughness_m, "roughness_m")?;
    if let Some(v_max) = max_velocity_m_s {
        check_positive(v_max, "max_velocity_m_s")?;
    }
    fluid.validate()?;

    let eval_increasing = |d_eq: f64| -> Result<f64> {
        let loss = duct_pressure_loss(
            DuctShape::Circular { diameter_m: d_eq },
            1.0,
            airflow_m3_s,
            roughness_m,
            &[],
            fluid,
        )?;
        Ok(target_friction_rate_pa_per_m - loss.friction_rate_pa_per_m)
    };

    let d_eq_fric = solve_monotone_increasing_root(
        eval_increasing,
        roughness_m,
        1.0e3,
        "target friction rate exceeds physical minimum diameter bound",
    )?;

    let initial_shape = match aspect_ratio {
        Some(ratio) => DuctShape::rectangular_from_equivalent_diameter(d_eq_fric, ratio)?,
        None => DuctShape::Circular {
            diameter_m: d_eq_fric,
        },
    };
    let (shape, velocity_limited) =
        apply_velocity_limit(initial_shape, airflow_m3_s, max_velocity_m_s)?;

    let final_loss = duct_pressure_loss(shape, 1.0, airflow_m3_s, roughness_m, &[], fluid)?;
    Ok(DuctSizingResult {
        shape,
        equivalent_diameter_m: shape.equivalent_diameter_m()?,
        velocity_m_s: final_loss.velocity_m_s,
        friction_rate_pa_per_m: final_loss.friction_rate_pa_per_m,
        velocity_pressure_pa: final_loss.velocity_pressure_pa,
        reynolds: final_loss.reynolds,
        friction_factor: final_loss.friction_factor,
        velocity_limited,
    })
}

/// Output from static-regain duct sizing for one downstream section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticRegainResult {
    /// Sized downstream duct cross-section.
    pub shape: DuctShape,
    /// Circular equivalent diameter in meters.
    pub equivalent_diameter_m: f64,
    /// Downstream mean air velocity in `m/s`.
    pub velocity_m_s: f64,
    /// Downstream velocity pressure in pascals (`Pa`).
    pub velocity_pressure_pa: f64,
    /// Reynolds number based on downstream hydraulic diameter and mean velocity.
    pub reynolds: f64,
    /// Colebrook-White Darcy-Weisbach friction factor.
    pub friction_factor: f64,
    /// Recovered static pressure `regain_factor * (P_v1 - P_v2)` in pascals (`Pa`).
    pub static_regain_pa: f64,
    /// Total downstream friction plus fitting pressure loss in pascals (`Pa`).
    pub section_loss_pa: f64,
    /// Downstream straight-duct friction loss in pascals (`Pa`).
    pub friction_loss_pa: f64,
    /// Downstream fitting local loss in pascals (`Pa`).
    pub fitting_loss_pa: f64,
    /// Net static pressure change `static_regain_pa - section_loss_pa` in pascals (`Pa`).
    pub net_static_change_pa: f64,
    /// `true` if `max_velocity_m_s` forced a larger section than static-regain balance.
    pub velocity_limited: bool,
}

/// Specification for one segment in a sequential static-regain duct run.
#[derive(Debug, Clone, PartialEq)]
pub struct StaticRegainSection {
    /// Segment volumetric airflow in `m^3/s` (`> 0`).
    pub airflow_m3_s: f64,
    /// Segment straight length in meters (`>= 0`).
    pub length_m: f64,
    /// Segment local fitting loss coefficients `C_0` (`>= 0`).
    pub fitting_loss_coeffs: Vec<f64>,
    /// Optional rectangular aspect ratio `width_m / height_m` (`None` sizes a circular duct).
    pub aspect_ratio: Option<f64>,
}

/// Sizes a downstream duct segment by the static-regain method so recovered static pressure
/// offsets straight friction plus fitting local losses.
#[allow(clippy::too_many_arguments)]
pub fn size_duct_static_regain(
    upstream_velocity_m_s: f64,
    airflow_m3_s: f64,
    length_m: f64,
    fitting_loss_coeffs: &[f64],
    roughness_m: f64,
    regain_factor: f64,
    max_velocity_m_s: Option<f64>,
    aspect_ratio: Option<f64>,
    fluid: &FluidSpec,
) -> Result<StaticRegainResult> {
    check_positive(upstream_velocity_m_s, "upstream_velocity_m_s")?;
    check_positive(airflow_m3_s, "airflow_m3_s")?;
    check_non_negative(length_m, "length_m")?;
    check_non_negative(roughness_m, "roughness_m")?;
    check_finite(regain_factor, "regain_factor")?;
    if regain_factor <= 0.0 || regain_factor > 1.0 {
        return Err(FluidError::OutOfRange(format!(
            "regain_factor must be within (0.0, 1.0], got {regain_factor}"
        )));
    }
    if let Some(v_max) = max_velocity_m_s {
        check_positive(v_max, "max_velocity_m_s")?;
    }
    if let Some(ratio) = aspect_ratio {
        check_positive(ratio, "aspect_ratio")?;
    }
    fluid.validate()?;

    let p_v1 = 0.5 * fluid.density_kg_m3 * upstream_velocity_m_s * upstream_velocity_m_s;
    let shape_from_deq = |d_eq: f64| -> Result<DuctShape> {
        match aspect_ratio {
            Some(ratio) => DuctShape::rectangular_from_equivalent_diameter(d_eq, ratio),
            None => Ok(DuctShape::Circular { diameter_m: d_eq }),
        }
    };

    let eval_net_static = |d_eq: f64| -> Result<f64> {
        let shape = shape_from_deq(d_eq)?;
        let loss = duct_pressure_loss(
            shape,
            length_m,
            airflow_m3_s,
            roughness_m,
            fitting_loss_coeffs,
            fluid,
        )?;
        let regain = regain_factor * (p_v1 - loss.velocity_pressure_pa);
        Ok(regain - loss.total_loss_pa)
    };

    let d_eq_regain = solve_monotone_increasing_root(
        eval_net_static,
        roughness_m,
        1.0e4,
        "static-regain balance requires diameter below roughness limit",
    )?;
    let initial_shape = shape_from_deq(d_eq_regain)?;
    let (shape, velocity_limited) =
        apply_velocity_limit(initial_shape, airflow_m3_s, max_velocity_m_s)?;

    let loss = duct_pressure_loss(
        shape,
        length_m,
        airflow_m3_s,
        roughness_m,
        fitting_loss_coeffs,
        fluid,
    )?;
    let static_regain_pa = regain_factor * (p_v1 - loss.velocity_pressure_pa);
    let net_static_change_pa = static_regain_pa - loss.total_loss_pa;

    Ok(StaticRegainResult {
        shape,
        equivalent_diameter_m: shape.equivalent_diameter_m()?,
        velocity_m_s: loss.velocity_m_s,
        velocity_pressure_pa: loss.velocity_pressure_pa,
        reynolds: loss.reynolds,
        friction_factor: loss.friction_factor,
        static_regain_pa,
        section_loss_pa: loss.total_loss_pa,
        friction_loss_pa: loss.friction_loss_pa,
        fitting_loss_pa: loss.fitting_loss_pa,
        net_static_change_pa,
        velocity_limited,
    })
}

/// Sizes a sequence of main/branch transitions from `initial_velocity_m_s` by chaining each
/// section's outlet velocity into the next [`size_duct_static_regain`] step.
pub fn size_duct_run_static_regain(
    initial_velocity_m_s: f64,
    sections: &[StaticRegainSection],
    roughness_m: f64,
    regain_factor: f64,
    max_velocity_m_s: Option<f64>,
    fluid: &FluidSpec,
) -> Result<Vec<StaticRegainResult>> {
    check_positive(initial_velocity_m_s, "initial_velocity_m_s")?;
    let mut results = Vec::with_capacity(sections.len());
    let mut upstream_v = initial_velocity_m_s;
    for section in sections {
        let res = size_duct_static_regain(
            upstream_v,
            section.airflow_m3_s,
            section.length_m,
            &section.fitting_loss_coeffs,
            roughness_m,
            regain_factor,
            max_velocity_m_s,
            section.aspect_ratio,
            fluid,
        )?;
        upstream_v = res.velocity_m_s;
        results.push(res);
    }
    Ok(results)
}

/// Unique section identifier inside a supply duct tree.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DuctSectionId(pub u32);

impl DuctSectionId {
    /// Creates a [`DuctSectionId`] from a raw `u32` identifier.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Returns the raw `u32` identifier.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl From<u32> for DuctSectionId {
    fn from(id: u32) -> Self {
        Self(id)
    }
}

impl fmt::Display for DuctSectionId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Duct sizing method applied across a supply duct tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum DuctSizingMethod {
    /// Equal-friction sizing targeting a constant straight-duct friction gradient (`Pa/m`).
    EqualFriction {
        /// Target friction gradient in `Pa/m` (`> 0`, typically `0.8..=1.2`).
        target_friction_rate_pa_per_m: f64,
    },
    /// Static-regain sizing starting from a root trunk design velocity (`m/s`).
    StaticRegain {
        /// Design air velocity in the AHU root trunk in `m/s` (`> 0`).
        initial_velocity_m_s: f64,
        /// Static pressure regain recovery factor in `(0.0, 1.0]` (default `0.75`).
        regain_factor: f64,
    },
}

/// Input specification for one section in a supply duct tree.
#[derive(Debug, Clone, PartialEq)]
pub struct DuctTreeSection {
    /// Unique section identifier.
    pub id: DuctSectionId,
    /// Upstream parent section (`None` for the single AHU root trunk).
    pub parent: Option<DuctSectionId>,
    /// Terminal diffuser volumetric airflow discharged at the downstream end of this section
    /// (`m^3/s`, `>= 0`).
    pub terminal_airflow_m3_s: f64,
    /// Straight duct length in meters (`>= 0`).
    pub length_m: f64,
    /// Local fitting loss coefficients `C_0` (`>= 0`).
    pub fitting_loss_coeffs: Vec<f64>,
    /// Downstream terminal diffuser, grille, or VAV box static pressure drop in pascals (`>= 0`).
    pub terminal_pressure_drop_pa: f64,
    /// Optional rectangular aspect ratio `width_m / height_m` (`None` sizes a circular duct).
    pub aspect_ratio: Option<f64>,
    /// Optional section-specific maximum velocity limit (`m/s`) for noise/erosion compliance.
    pub max_velocity_m_s: Option<f64>,
}

/// Configuration for supply duct tree sizing via [`size_duct_tree`].
#[derive(Debug, Clone, PartialEq)]
pub struct DuctTreeConfig {
    /// Equal-friction or static-regain sizing method.
    pub method: DuctSizingMethod,
    /// Absolute duct wall roughness in meters (`>= 0`, default [`GALVANIZED_STEEL_ROUGHNESS_M`]).
    pub roughness_m: f64,
    /// Optional default maximum velocity limit (`m/s`) applied when a section omits `max_velocity_m_s`.
    pub default_max_velocity_m_s: Option<f64>,
    /// Optional standard sheet-metal rounding increment in meters (e.g. `0.025` or `0.050`).
    pub size_increment_m: Option<f64>,
    /// Overall fan + drive + motor efficiency in `(0.0, 1.0]` used for fan power calculation.
    pub fan_total_efficiency: f64,
    /// Internal AHU coil, filter, and damper static pressure loss in pascals (`>= 0`).
    pub ahu_internal_loss_pa: f64,
    /// Air thermophysical properties (default [`FluidSpec::air_20c`]).
    pub fluid: FluidSpec,
}

impl Default for DuctTreeConfig {
    fn default() -> Self {
        Self {
            method: DuctSizingMethod::EqualFriction {
                target_friction_rate_pa_per_m: 1.0,
            },
            roughness_m: GALVANIZED_STEEL_ROUGHNESS_M,
            default_max_velocity_m_s: None,
            size_increment_m: None,
            fan_total_efficiency: 0.65,
            ahu_internal_loss_pa: 0.0,
            fluid: FluidSpec::air_20c(),
        }
    }
}

impl DuctTreeConfig {
    /// Validates sizing method parameters, roughness, efficiency, and fluid properties.
    pub fn validate(&self) -> Result<()> {
        match self.method {
            DuctSizingMethod::EqualFriction {
                target_friction_rate_pa_per_m,
            } => {
                check_positive(
                    target_friction_rate_pa_per_m,
                    "target_friction_rate_pa_per_m",
                )?;
            }
            DuctSizingMethod::StaticRegain {
                initial_velocity_m_s,
                regain_factor,
            } => {
                check_positive(initial_velocity_m_s, "initial_velocity_m_s")?;
                check_finite(regain_factor, "regain_factor")?;
                if regain_factor <= 0.0 || regain_factor > 1.0 {
                    return Err(FluidError::OutOfRange(format!(
                        "regain_factor must be within (0.0, 1.0], got {regain_factor}"
                    )));
                }
            }
        }
        check_non_negative(self.roughness_m, "roughness_m")?;
        if let Some(v_max) = self.default_max_velocity_m_s {
            check_positive(v_max, "default_max_velocity_m_s")?;
        }
        if let Some(inc) = self.size_increment_m {
            check_positive(inc, "size_increment_m")?;
        }
        check_finite(self.fan_total_efficiency, "fan_total_efficiency")?;
        if self.fan_total_efficiency <= 0.0 || self.fan_total_efficiency > 1.0 {
            return Err(FluidError::OutOfRange(format!(
                "fan_total_efficiency must be within (0.0, 1.0], got {}",
                self.fan_total_efficiency
            )));
        }
        check_non_negative(self.ahu_internal_loss_pa, "ahu_internal_loss_pa")?;
        self.fluid.validate()?;
        Ok(())
    }
}

/// Sized hydraulic and acoustic/velocity compliance output for one section in a duct tree.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SizedDuctSection {
    /// Section identifier.
    pub id: DuctSectionId,
    /// Upstream parent section (`None` for the root trunk).
    pub parent: Option<DuctSectionId>,
    /// Accumulated volumetric airflow carried by this section in `m^3/s`.
    pub airflow_m3_s: f64,
    /// Final duct cross-section (after optional standard increment rounding).
    pub shape: DuctShape,
    /// Circular equivalent diameter in meters.
    pub equivalent_diameter_m: f64,
    /// Mean air velocity in `m/s`.
    pub velocity_m_s: f64,
    /// Reynolds number based on hydraulic diameter and mean velocity.
    pub reynolds: f64,
    /// Colebrook-White Darcy-Weisbach friction factor.
    pub friction_factor: f64,
    /// Straight-duct friction gradient in `Pa/m`.
    pub friction_rate_pa_per_m: f64,
    /// Straight-duct friction pressure loss in pascals (`Pa`).
    pub friction_loss_pa: f64,
    /// Local fitting pressure loss in pascals (`Pa`).
    pub fitting_loss_pa: f64,
    /// Total section loss `friction_loss_pa + fitting_loss_pa` in pascals (`Pa`).
    pub section_loss_pa: f64,
    /// Dynamic velocity pressure `0.5 * rho * v^2` in pascals (`Pa`).
    pub velocity_pressure_pa: f64,
    /// Static pressure regained from upstream transition (`0.0` for equal-friction or root).
    pub static_regain_pa: f64,
    /// Net static pressure drop across this section `section_loss_pa - static_regain_pa` (`Pa`).
    pub net_static_loss_pa: f64,
    /// Effective maximum velocity limit (`m/s`) applied to this section, if any.
    pub velocity_limit_m_s: Option<f64>,
    /// `true` if the velocity limit governed the continuous duct size before optional rounding.
    pub velocity_limited: bool,
    /// `true` if `velocity_m_s` satisfies `velocity_limit_m_s` (or no limit was set).
    pub velocity_compliant: bool,
}

/// Complete supply duct tree sizing report from terminal diffusers back to the AHU.
#[derive(Debug, Clone, PartialEq)]
pub struct DuctTreeSolution {
    /// Per-section sizing and pressure loss results indexed by [`DuctSectionId`].
    pub sections: BTreeMap<DuctSectionId, SizedDuctSection>,
    /// Total supply airflow at the AHU root trunk in `m^3/s`.
    pub total_airflow_m3_s: f64,
    /// Ordered section IDs along the critical (index) path from root trunk to terminal diffuser.
    pub critical_path: Vec<DuctSectionId>,
    /// Critical path total static pressure required at the AHU in pascals (`Pa`).
    pub critical_path_static_pressure_pa: f64,
    /// Required fan input power `Q_total * dP_crit / eta` in watts (`W`).
    pub fan_power_w: f64,
    /// `true` if every section satisfies its velocity/noise compliance limit.
    pub all_velocity_compliant: bool,
}

/// Sizes a multi-section supply duct tree from terminal diffusers back to the AHU, reporting
/// critical path total static pressure (`Pa`), fan power (`W`), and per-section velocity/noise
/// compliance.
pub fn size_duct_tree(
    sections: &[DuctTreeSection],
    config: &DuctTreeConfig,
) -> Result<DuctTreeSolution> {
    config.validate()?;
    if sections.is_empty() {
        return Err(FluidError::InvalidParameter(
            "duct tree must contain at least one section".to_string(),
        ));
    }

    let n = sections.len();
    let mut id_to_idx = HashMap::with_capacity(n);
    let mut root_idx: Option<usize> = None;

    for (idx, sec) in sections.iter().enumerate() {
        check_non_negative(sec.terminal_airflow_m3_s, "terminal_airflow_m3_s")?;
        check_non_negative(sec.length_m, "length_m")?;
        check_non_negative(sec.terminal_pressure_drop_pa, "terminal_pressure_drop_pa")?;
        for (c_idx, &c0) in sec.fitting_loss_coeffs.iter().enumerate() {
            if !c0.is_finite() || c0 < 0.0 {
                check_non_negative(c0, &format!("fitting_loss_coeffs[{c_idx}]"))?;
            }
        }
        if let Some(ar) = sec.aspect_ratio {
            check_positive(ar, "aspect_ratio")?;
        }
        if let Some(v_max) = sec.max_velocity_m_s {
            check_positive(v_max, "max_velocity_m_s")?;
        }
        if id_to_idx.insert(sec.id, idx).is_some() {
            return Err(FluidError::InvalidParameter(format!(
                "duplicate duct section id: {}",
                sec.id
            )));
        }
        if sec.parent.is_none() {
            if root_idx.is_some() {
                return Err(FluidError::InvalidParameter(
                    "duct tree must have exactly one root section (parent == None)".to_string(),
                ));
            }
            root_idx = Some(idx);
        }
    }

    let root = root_idx.ok_or_else(|| {
        FluidError::InvalidParameter(
            "duct tree must have a root section with parent == None".to_string(),
        )
    })?;

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (idx, sec) in sections.iter().enumerate() {
        if let Some(parent_id) = sec.parent {
            if parent_id == sec.id {
                return Err(FluidError::InvalidParameter(format!(
                    "duct section {} cannot be its own parent",
                    sec.id
                )));
            }
            let &p_idx = id_to_idx.get(&parent_id).ok_or_else(|| {
                FluidError::InvalidParameter(format!(
                    "duct section {} references unknown parent {}",
                    sec.id, parent_id
                ))
            })?;
            children[p_idx].push(idx);
        }
    }

    // BFS from root to verify connected acyclic tree and produce topological order.
    let mut topo = Vec::with_capacity(n);
    let mut queue = VecDeque::new();
    let mut visited = vec![false; n];
    visited[root] = true;
    queue.push_back(root);
    while let Some(u) = queue.pop_front() {
        topo.push(u);
        for &c in &children[u] {
            if visited[c] {
                return Err(FluidError::InvalidParameter(format!(
                    "cycle detected in duct tree at section {}",
                    sections[c].id
                )));
            }
            visited[c] = true;
            queue.push_back(c);
        }
    }
    if topo.len() != n {
        return Err(FluidError::InvalidParameter(
            "duct tree contains disconnected sections or a cycle".to_string(),
        ));
    }

    // Bottom-up airflow accumulation from terminal diffusers back to the AHU root.
    let mut airflows = vec![0.0; n];
    for &u in topo.iter().rev() {
        let mut q = sections[u].terminal_airflow_m3_s;
        for &c in &children[u] {
            q += airflows[c];
        }
        if q <= 0.0 {
            return Err(FluidError::InvalidParameter(format!(
                "duct section {} carries zero accumulated airflow",
                sections[u].id
            )));
        }
        airflows[u] = q;
    }

    // Top-down sizing from AHU root trunk through branches to terminals.
    let mut sized_vec: Vec<Option<SizedDuctSection>> = vec![None; n];
    for &u in &topo {
        let sec = &sections[u];
        let q = airflows[u];
        let v_limit = sec.max_velocity_m_s.or(config.default_max_velocity_m_s);

        let (mut shape, velocity_limited, upstream_pv) = match config.method {
            DuctSizingMethod::EqualFriction {
                target_friction_rate_pa_per_m,
            } => {
                let res = size_equal_friction_inner(
                    q,
                    target_friction_rate_pa_per_m,
                    sec.aspect_ratio,
                    v_limit,
                    config.roughness_m,
                    &config.fluid,
                )?;
                (res.shape, res.velocity_limited, None)
            }
            DuctSizingMethod::StaticRegain {
                initial_velocity_m_s,
                regain_factor,
            } => {
                if let Some(parent_id) = sec.parent {
                    let &p_idx = id_to_idx.get(&parent_id).ok_or_else(|| {
                        FluidError::InvalidParameter(format!(
                            "duct section {} references unknown parent {}",
                            sec.id, parent_id
                        ))
                    })?;
                    let parent_sized = sized_vec[p_idx].ok_or_else(|| {
                        FluidError::InvalidParameter("parent section not sized".to_string())
                    })?;
                    let res = size_duct_static_regain(
                        parent_sized.velocity_m_s,
                        q,
                        sec.length_m,
                        &sec.fitting_loss_coeffs,
                        config.roughness_m,
                        regain_factor,
                        v_limit,
                        sec.aspect_ratio,
                        &config.fluid,
                    )?;
                    (
                        res.shape,
                        res.velocity_limited,
                        Some((parent_sized.velocity_pressure_pa, regain_factor)),
                    )
                } else {
                    let (v_design, v_lim) = match v_limit {
                        Some(limit) if initial_velocity_m_s > limit => (limit, true),
                        _ => (initial_velocity_m_s, false),
                    };
                    let root_shape = shape_for_velocity(q, v_design, sec.aspect_ratio)?;
                    (root_shape, v_lim, None)
                }
            }
        };

        if let Some(inc) = config.size_increment_m {
            shape = shape.round_up_to_increment(inc)?;
        }

        let loss = duct_pressure_loss(
            shape,
            sec.length_m,
            q,
            config.roughness_m,
            &sec.fitting_loss_coeffs,
            &config.fluid,
        )?;
        let static_regain_pa = match upstream_pv {
            Some((p_v_parent, r_factor)) => r_factor * (p_v_parent - loss.velocity_pressure_pa),
            None => 0.0,
        };
        let net_static_loss_pa = loss.total_loss_pa - static_regain_pa;
        let velocity_compliant = match v_limit {
            Some(limit) => loss.velocity_m_s <= limit + 1.0e-9,
            None => true,
        };

        sized_vec[u] = Some(SizedDuctSection {
            id: sec.id,
            parent: sec.parent,
            airflow_m3_s: q,
            shape,
            equivalent_diameter_m: shape.equivalent_diameter_m()?,
            velocity_m_s: loss.velocity_m_s,
            reynolds: loss.reynolds,
            friction_factor: loss.friction_factor,
            friction_rate_pa_per_m: loss.friction_rate_pa_per_m,
            friction_loss_pa: loss.friction_loss_pa,
            fitting_loss_pa: loss.fitting_loss_pa,
            section_loss_pa: loss.total_loss_pa,
            velocity_pressure_pa: loss.velocity_pressure_pa,
            static_regain_pa,
            net_static_loss_pa,
            velocity_limit_m_s: v_limit,
            velocity_limited,
            velocity_compliant,
        });
    }

    // Bottom-up critical path static pressure evaluation.
    let mut subtree_dp = vec![0.0; n];
    let mut next_on_crit: Vec<Option<usize>> = vec![None; n];
    for &u in topo.iter().rev() {
        let sized = sized_vec[u].ok_or_else(|| {
            FluidError::InvalidParameter("missing sized duct section".to_string())
        })?;
        let mut best_downstream = f64::NEG_INFINITY;
        let mut best_child = None;

        if children[u].is_empty() || sections[u].terminal_airflow_m3_s > 0.0 {
            best_downstream = sections[u].terminal_pressure_drop_pa;
        }
        for &c in &children[u] {
            if subtree_dp[c] > best_downstream {
                best_downstream = subtree_dp[c];
                best_child = Some(c);
            }
        }
        subtree_dp[u] = sized.net_static_loss_pa + best_downstream;
        next_on_crit[u] = best_child;
    }

    let mut critical_path = Vec::new();
    let mut cursor = Some(root);
    while let Some(u) = cursor {
        critical_path.push(sections[u].id);
        cursor = next_on_crit[u];
    }

    let critical_path_static_pressure_pa =
        (config.ahu_internal_loss_pa + subtree_dp[root]).max(0.0);
    let total_airflow_m3_s = airflows[root];
    let fan_power_w =
        total_airflow_m3_s * critical_path_static_pressure_pa / config.fan_total_efficiency;

    let mut section_map = BTreeMap::new();
    let mut all_velocity_compliant = true;
    for slot in sized_vec {
        let s = slot.ok_or_else(|| {
            FluidError::InvalidParameter("missing sized duct section".to_string())
        })?;
        if !s.velocity_compliant {
            all_velocity_compliant = false;
        }
        section_map.insert(s.id, s);
    }

    Ok(DuctTreeSolution {
        sections: section_map,
        total_airflow_m3_s,
        critical_path,
        critical_path_static_pressure_pa,
        fan_power_w,
        all_velocity_compliant,
    })
}

fn shape_for_velocity(
    airflow_m3_s: f64,
    velocity_m_s: f64,
    aspect_ratio: Option<f64>,
) -> Result<DuctShape> {
    let area = airflow_m3_s / velocity_m_s;
    match aspect_ratio {
        Some(ratio) => {
            let height_m = (area / ratio).sqrt();
            let width_m = ratio * height_m;
            Ok(DuctShape::Rectangular { width_m, height_m })
        }
        None => Ok(DuctShape::Circular {
            diameter_m: (4.0 * area / PI).sqrt(),
        }),
    }
}

fn apply_velocity_limit(
    shape: DuctShape,
    airflow_m3_s: f64,
    max_velocity_m_s: Option<f64>,
) -> Result<(DuctShape, bool)> {
    let Some(v_max) = max_velocity_m_s else {
        return Ok((shape, false));
    };
    let v_curr = airflow_m3_s / shape.area_m2()?;
    if v_curr <= v_max {
        return Ok((shape, false));
    }
    let scale = (v_curr / v_max).sqrt();
    let resized = match shape {
        DuctShape::Circular { diameter_m } => DuctShape::Circular {
            diameter_m: diameter_m * scale,
        },
        DuctShape::Rectangular { width_m, height_m } => DuctShape::Rectangular {
            width_m: width_m * scale,
            height_m: height_m * scale,
        },
    };
    Ok((resized, true))
}

fn solve_monotone_increasing_root<F>(
    eval: F,
    roughness_m: f64,
    hi_limit: f64,
    out_of_range_msg: &str,
) -> Result<f64>
where
    F: Fn(f64) -> Result<f64>,
{
    let min_allowed = (1.001 * roughness_m).max(1.0e-6);
    let mut lo = (1.01 * roughness_m).max(1.0e-3);
    while eval(lo)? > 0.0 {
        lo *= 0.5;
        if lo <= min_allowed {
            if eval(min_allowed)? <= 0.0 {
                lo = min_allowed;
                break;
            }
            return Err(FluidError::OutOfRange(out_of_range_msg.to_string()));
        }
    }

    let mut hi = lo.max(0.1);
    while eval(hi)? < 0.0 {
        hi *= 2.0;
        if hi > hi_limit {
            return Err(FluidError::ConvergenceFailed {
                iterations: 0,
                max_residual: eval(hi)?.abs(),
            });
        }
    }

    for _ in 0..80 {
        let mid = (lo * hi).sqrt();
        if eval(mid)? < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok((lo * hi).sqrt())
}

#[cfg(test)]
mod tests {
    use mepr_core::FluidSpec;

    use super::{
        DuctShape, GALVANIZED_STEEL_ROUGHNESS_M, StaticRegainSection, duct_pressure_loss,
        size_duct_equal_friction, size_duct_run_static_regain, size_duct_static_regain,
        size_rectangular_duct_equal_friction,
    };
    use crate::error::{FluidError, Result};

    #[test]
    fn huebscher_equivalent_diameter_and_roundtrip_match_analytical() -> Result<()> {
        let rect = DuctShape::Rectangular {
            width_m: 0.6,
            height_m: 0.3,
        };
        let d_e_expected = 1.30 * (0.6_f64 * 0.3).powf(0.625) / (0.6_f64 + 0.3).powf(0.25);
        assert!((rect.equivalent_diameter_m()? - d_e_expected).abs() < 1.0e-12);

        // Square duct identity: d_e = 1.30 / 2^0.25 * a
        let sq = DuctShape::Rectangular {
            width_m: 0.4,
            height_m: 0.4,
        };
        let sq_expected = (1.30 / 2.0_f64.powf(0.25)) * 0.4;
        assert!((sq.equivalent_diameter_m()? - sq_expected).abs() < 1.0e-12);

        // Inverse sizing preserves aspect ratio and equivalent diameter exactly
        let rebuilt = DuctShape::rectangular_from_equivalent_diameter(d_e_expected, 2.0)?;
        assert!((rebuilt.equivalent_diameter_m()? - d_e_expected).abs() < 1.0e-12);
        match rebuilt {
            DuctShape::Rectangular { width_m, height_m } => {
                assert!((width_m - 0.6).abs() < 1.0e-12);
                assert!((height_m - 0.3).abs() < 1.0e-12);
            }
            DuctShape::Circular { .. } => {
                return Err(FluidError::InvalidParameter("expected rectangular".into()));
            }
        }
        Ok(())
    }

    #[test]
    fn equal_friction_sizing_and_velocity_limit_and_loss_verification() -> Result<()> {
        let air = FluidSpec::air_20c();
        let airflow = 0.8; // m^3/s (~1695 CFM)
        let target_rate = 1.0; // Pa/m

        let sized = size_duct_equal_friction(
            airflow,
            target_rate,
            None,
            GALVANIZED_STEEL_ROUGHNESS_M,
            &air,
        )?;
        assert!(!sized.velocity_limited);
        assert!((sized.friction_rate_pa_per_m - target_rate).abs() < 1.0e-9);

        let loss = duct_pressure_loss(
            sized.shape,
            25.0,
            airflow,
            GALVANIZED_STEEL_ROUGHNESS_M,
            &[0.35, 0.90],
            &air,
        )?;
        assert!((loss.friction_loss_pa - 25.0 * target_rate).abs() < 1.0e-7);
        assert!((loss.fitting_loss_pa - 1.25 * loss.velocity_pressure_pa).abs() < 1.0e-10);
        assert!(
            (loss.total_loss_pa - (loss.friction_loss_pa + loss.fitting_loss_pa)).abs() < 1.0e-10
        );

        // Velocity cap below equal-friction velocity enlarges duct and caps velocity cleanly
        let capped = size_duct_equal_friction(
            airflow,
            target_rate,
            Some(5.0),
            GALVANIZED_STEEL_ROUGHNESS_M,
            &air,
        )?;
        assert!(capped.velocity_limited);
        assert!((capped.velocity_m_s - 5.0).abs() < 1.0e-10);
        assert!(capped.friction_rate_pa_per_m < target_rate);

        // Rectangular equal-friction sizing matches target friction rate
        let rect_sized = size_rectangular_duct_equal_friction(
            airflow,
            target_rate,
            2.0,
            None,
            GALVANIZED_STEEL_ROUGHNESS_M,
            &air,
        )?;
        assert!((rect_sized.friction_rate_pa_per_m - target_rate).abs() < 1.0e-9);
        Ok(())
    }

    #[test]
    fn static_regain_sizing_balances_regain_against_friction_and_fittings() -> Result<()> {
        let air = FluidSpec::air_20c();
        let res = size_duct_static_regain(
            12.0,
            0.6,
            15.0,
            &[0.25, 0.45],
            GALVANIZED_STEEL_ROUGHNESS_M,
            0.75,
            None,
            None,
            &air,
        )?;
        assert!(!res.velocity_limited);
        assert!(res.velocity_m_s < 12.0);
        assert!((res.static_regain_pa - res.section_loss_pa).abs() < 1.0e-8);
        assert!(res.net_static_change_pa.abs() < 1.0e-8);

        // Rectangular static-regain sizing also achieves exact zero net static pressure change
        let rect_res = size_duct_static_regain(
            12.0,
            0.6,
            15.0,
            &[0.3],
            GALVANIZED_STEEL_ROUGHNESS_M,
            1.0,
            None,
            Some(2.0),
            &air,
        )?;
        assert!(rect_res.net_static_change_pa.abs() < 1.0e-8);

        // Chained multi-section static-regain run reduces velocity downstream monotonically
        let run = size_duct_run_static_regain(
            11.0,
            &[
                StaticRegainSection {
                    airflow_m3_s: 1.2,
                    length_m: 12.0,
                    fitting_loss_coeffs: vec![0.2],
                    aspect_ratio: None,
                },
                StaticRegainSection {
                    airflow_m3_s: 0.7,
                    length_m: 10.0,
                    fitting_loss_coeffs: vec![0.35],
                    aspect_ratio: Some(1.5),
                },
            ],
            GALVANIZED_STEEL_ROUGHNESS_M,
            0.75,
            None,
            &air,
        )?;
        assert_eq!(run.len(), 2);
        assert!(run[0].velocity_m_s < 11.0);
        assert!(run[1].velocity_m_s < run[0].velocity_m_s);
        assert!(run[0].net_static_change_pa.abs() < 1.0e-8);
        assert!(run[1].net_static_change_pa.abs() < 1.0e-8);
        Ok(())
    }
}
