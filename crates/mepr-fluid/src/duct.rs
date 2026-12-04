//! ASHRAE HVAC duct cross-section equivalents, pressure loss, equal-friction sizing, and
//! static-regain sizing.

use std::f64::consts::PI;

use mepr_core::FluidSpec;

use crate::error::{FluidError, Result, check_finite, check_non_negative, check_positive};
use crate::hydraulics::darcy_weisbach_friction;

/// Standard galvanized steel duct absolute wall roughness in meters (`0.09 mm`).
pub const GALVANIZED_STEEL_ROUGHNESS_M: f64 = 9.0e-5;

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
        check_non_negative(c0, &format!("fitting_loss_coeffs[{idx}]"))?;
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
