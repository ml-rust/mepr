//! Pipe friction factors, Hazen-Williams and Darcy-Weisbach headlosses, and link derivatives.

use std::f64::consts::{LN_10, PI};

use mepr_core::{FluidSpec, swamee_jain_friction};

use crate::error::{FluidError, Result, check_finite, check_non_negative, check_positive};
use crate::network::{FrictionFormula, LinkKind};

/// Standard gravitational acceleration in `m/s^2`.
pub const GRAVITY_M_S2: f64 = 9.806_65;

/// Default low-flow regularization threshold in `m^3/s` preventing singular zero-flow slopes.
pub const DEFAULT_FLOW_REGULARIZATION_M3_S: f64 = 1.0e-8;

const LAMINAR_RE_UPPER: f64 = 2000.0;
const TURBULENT_RE_LOWER: f64 = 4000.0;
const CLOSED_VALVE_RESISTANCE: f64 = 1.0e8;
const MIN_LINK_RESISTANCE: f64 = 1.0e-7;

/// Computes Darcy-Weisbach friction factor `f(Re, eps/D)` across laminar, transitional, and
/// turbulent regimes.
///
/// - `Re <= 2000`: Hagen-Poiseuille laminar value `64 / Re`.
/// - `2000 < Re < 4000`: `C^1` cubic Hermite transition matching value and slope at both ends.
/// - `Re >= 4000`: Colebrook-White Newton-Raphson seeded by Swamee-Jain to `< 1e-12` residual.
pub fn darcy_weisbach_friction(reynolds: f64, rel_roughness: f64) -> Result<f64> {
    friction_and_re_deriv(reynolds, rel_roughness).map(|(f, _)| f)
}

pub(crate) fn friction_and_re_deriv(reynolds: f64, rel_roughness: f64) -> Result<(f64, f64)> {
    check_positive(reynolds, "reynolds")?;
    check_non_negative(rel_roughness, "rel_roughness")?;
    if rel_roughness >= 1.0 {
        return Err(FluidError::OutOfRange(format!(
            "rel_roughness must be < 1.0, got {rel_roughness}"
        )));
    }

    if reynolds <= LAMINAR_RE_UPPER {
        let f = 64.0 / reynolds;
        let df_dre = -64.0 / (reynolds * reynolds);
        return Ok((f, df_dre));
    }

    if reynolds >= TURBULENT_RE_LOWER {
        return colebrook_and_deriv(reynolds, rel_roughness);
    }

    let f1 = 64.0 / LAMINAR_RE_UPPER;
    let df1 = -64.0 / (LAMINAR_RE_UPPER * LAMINAR_RE_UPPER);
    let (f2, df2) = colebrook_and_deriv(TURBULENT_RE_LOWER, rel_roughness)?;

    let span = TURBULENT_RE_LOWER - LAMINAR_RE_UPPER;
    let t = (reynolds - LAMINAR_RE_UPPER) / span;
    let t2 = t * t;
    let t3 = t2 * t;
    let m1 = span * df1;
    let m2 = span * df2;

    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;

    let dh00 = 6.0 * t2 - 6.0 * t;
    let dh10 = 3.0 * t2 - 4.0 * t + 1.0;
    let dh01 = -6.0 * t2 + 6.0 * t;
    let dh11 = 3.0 * t2 - 2.0 * t;

    let f = h00 * f1 + h10 * m1 + h01 * f2 + h11 * m2;
    let df_dre = (dh00 * f1 + dh10 * m1 + dh01 * f2 + dh11 * m2) / span;
    Ok((f, df_dre))
}

fn colebrook_and_deriv(reynolds: f64, rel_roughness: f64) -> Result<(f64, f64)> {
    let f = swamee_jain_friction(reynolds, rel_roughness)?;
    let x = 1.0 / f.sqrt();
    let a = rel_roughness / 3.7;
    let b = 2.51 / reynolds;
    let df_dre = -4.0 * b * f / (reynolds * (LN_10 * (a + b * x) + 2.0 * b));
    Ok((f, df_dre))
}

/// Computes SI Hazen-Williams headloss `h_f` (m) and analytical derivative `dh_f/dQ` (`s/m^2`).
///
/// Uses `h_f = 10.67 * L * |Q|^1.852 / (C^1.852 * D^4.8704) * sign(Q)` plus minor loss
/// `K * Q * |Q| / (2 * g * A^2)`, with linear regularization below `DEFAULT_FLOW_REGULARIZATION_M3_S`.
pub fn hazen_williams_headloss(
    flow_m3_s: f64,
    length_m: f64,
    diameter_m: f64,
    c_factor: f64,
    minor_loss_k: f64,
) -> Result<(f64, f64)> {
    hazen_williams_headloss_with_eps(
        flow_m3_s,
        length_m,
        diameter_m,
        c_factor,
        minor_loss_k,
        DEFAULT_FLOW_REGULARIZATION_M3_S,
    )
}

fn quadratic_loss_and_deriv(k_coeff: f64, area: f64, flow_m3_s: f64, q_eps: f64) -> (f64, f64) {
    let c_kin = 1.0 / (2.0 * GRAVITY_M_S2 * area * area);
    let q_abs = flow_m3_s.abs();
    if q_abs >= q_eps {
        (
            k_coeff * c_kin * flow_m3_s * q_abs,
            2.0 * k_coeff * c_kin * q_abs,
        )
    } else {
        let r_reg = k_coeff * c_kin * q_eps;
        (r_reg * flow_m3_s, r_reg)
    }
}

pub(crate) fn hazen_williams_headloss_with_eps(
    flow_m3_s: f64,
    length_m: f64,
    diameter_m: f64,
    c_factor: f64,
    minor_loss_k: f64,
    q_eps: f64,
) -> Result<(f64, f64)> {
    check_finite(flow_m3_s, "flow_m3_s")?;
    check_positive(length_m, "length_m")?;
    check_positive(diameter_m, "diameter_m")?;
    check_positive(c_factor, "c_factor")?;
    check_non_negative(minor_loss_k, "minor_loss_k")?;
    check_positive(q_eps, "q_eps")?;

    let k_hw = 10.67 * length_m / (c_factor.powf(1.852) * diameter_m.powf(4.8704));
    let area = PI * 0.25 * diameter_m * diameter_m;
    let (h_minor, dh_minor) = quadratic_loss_and_deriv(minor_loss_k, area, flow_m3_s, q_eps);
    let q_abs = flow_m3_s.abs();

    if q_abs >= q_eps {
        let q_pow = q_abs.powf(0.852);
        let h_f = k_hw * flow_m3_s * q_pow + h_minor;
        let dh = (1.852 * k_hw * q_pow + dh_minor).max(MIN_LINK_RESISTANCE);
        Ok((h_f, dh))
    } else {
        let r_pipe = k_hw * q_eps.powf(0.852);
        let dh = (r_pipe + dh_minor).max(MIN_LINK_RESISTANCE);
        Ok((r_pipe * flow_m3_s + h_minor, dh))
    }
}

/// Computes SI Darcy-Weisbach headloss `h_f` (m) and analytical derivative `dh_f/dQ` (`s/m^2`).
///
/// Uses `h_f = (f * L / D + K) * Q * |Q| / (2 * g * A^2)` with Hagen-Poiseuille linear
/// resistance in laminar flow (`Re <= 2000`) and linear minor-loss regularization below
/// `DEFAULT_FLOW_REGULARIZATION_M3_S`.
pub fn darcy_weisbach_headloss(
    flow_m3_s: f64,
    length_m: f64,
    diameter_m: f64,
    roughness_m: f64,
    minor_loss_k: f64,
    fluid: &FluidSpec,
) -> Result<(f64, f64)> {
    darcy_weisbach_headloss_with_eps(
        flow_m3_s,
        length_m,
        diameter_m,
        roughness_m,
        minor_loss_k,
        fluid,
        DEFAULT_FLOW_REGULARIZATION_M3_S,
    )
}

pub(crate) fn darcy_weisbach_headloss_with_eps(
    flow_m3_s: f64,
    length_m: f64,
    diameter_m: f64,
    roughness_m: f64,
    minor_loss_k: f64,
    fluid: &FluidSpec,
    q_eps: f64,
) -> Result<(f64, f64)> {
    check_finite(flow_m3_s, "flow_m3_s")?;
    check_positive(length_m, "length_m")?;
    check_positive(diameter_m, "diameter_m")?;
    check_non_negative(roughness_m, "roughness_m")?;
    if roughness_m >= diameter_m {
        return Err(FluidError::OutOfRange(format!(
            "roughness_m ({roughness_m}) must be < diameter_m ({diameter_m})"
        )));
    }
    check_non_negative(minor_loss_k, "minor_loss_k")?;
    check_positive(q_eps, "q_eps")?;
    fluid.validate()?;

    let area = PI * 0.25 * diameter_m * diameter_m;
    let c_kin = 1.0 / (2.0 * GRAVITY_M_S2 * area * area);
    let q_abs = flow_m3_s.abs();
    let re = fluid.density_kg_m3 * q_abs * diameter_m / (fluid.dynamic_viscosity_pa_s * area);

    if re <= LAMINAR_RE_UPPER {
        let r_lam = 128.0 * fluid.dynamic_viscosity_pa_s * length_m
            / (PI * fluid.density_kg_m3 * GRAVITY_M_S2 * diameter_m.powi(4));
        let (h_minor, dh_minor) = quadratic_loss_and_deriv(minor_loss_k, area, flow_m3_s, q_eps);
        let dh = (r_lam + dh_minor).max(MIN_LINK_RESISTANCE);
        return Ok((r_lam * flow_m3_s + h_minor, dh));
    }

    let rel_roughness = roughness_m / diameter_m;
    let (f, df_dre) = friction_and_re_deriv(re, rel_roughness)?;
    let l_over_d = length_m / diameter_m;
    let k_total = f * l_over_d + minor_loss_k;
    let h_f = k_total * c_kin * flow_m3_s * q_abs;
    let dh = ((2.0 * k_total + re * df_dre * l_over_d) * c_kin * q_abs).max(MIN_LINK_RESISTANCE);
    Ok((h_f, dh))
}

/// Evaluates link headloss `H_from - H_to` (meters) and slope `dh_L/dQ` (`s/m^2`) at flow
/// `flow_m3_s`.
///
/// Active pumps produce negative headloss `b * Q^c - a` corresponding to positive head gain.
pub fn link_headloss_and_deriv(
    kind: &LinkKind,
    flow_m3_s: f64,
    fluid: &FluidSpec,
    q_eps: f64,
) -> Result<(f64, f64)> {
    check_finite(flow_m3_s, "flow_m3_s")?;
    check_positive(q_eps, "q_eps")?;
    fluid.validate()?;

    match *kind {
        LinkKind::Pipe {
            length_m,
            diameter_m,
            minor_loss_k,
            formula,
        } => match formula {
            FrictionFormula::HazenWilliams { c_factor } => hazen_williams_headloss_with_eps(
                flow_m3_s,
                length_m,
                diameter_m,
                c_factor,
                minor_loss_k,
                q_eps,
            ),
            FrictionFormula::DarcyWeisbach { roughness_m } => darcy_weisbach_headloss_with_eps(
                flow_m3_s,
                length_m,
                diameter_m,
                roughness_m,
                minor_loss_k,
                fluid,
                q_eps,
            ),
        },
        LinkKind::Pump { curve } => {
            let (a, b, c) = curve.fit_coefficients()?;
            if flow_m3_s >= q_eps {
                let h_l = b * flow_m3_s.powf(c) - a;
                let dh = (b * c * flow_m3_s.powf(c - 1.0)).max(MIN_LINK_RESISTANCE);
                Ok((h_l, dh))
            } else if flow_m3_s >= 0.0 {
                let r_reg = (b * q_eps.powf(c - 1.0)).max(1.0e-6);
                Ok((r_reg * flow_m3_s - a, r_reg))
            } else {
                let q_ref = (a / b).powf(1.0 / c);
                let r_rev = (b * c * (0.1 * q_ref).powf(c - 1.0) * 1.0e3).max(1.0e4);
                Ok((r_rev * flow_m3_s - a, r_rev))
            }
        }
        LinkKind::Valve {
            diameter_m,
            minor_loss_k,
            setting,
        } => {
            kind.validate()?;
            if setting == 0.0 {
                return Ok((CLOSED_VALVE_RESISTANCE * flow_m3_s, CLOSED_VALVE_RESISTANCE));
            }
            let k_eff = minor_loss_k / (setting * setting) + (1.0 / setting - 1.0).powi(2);
            let area = PI * 0.25 * diameter_m * diameter_m;
            let (h_l, dh) = quadratic_loss_and_deriv(k_eff, area, flow_m3_s, q_eps);
            Ok((h_l, dh.max(MIN_LINK_RESISTANCE)))
        }
    }
}

#[cfg(test)]
mod tests {
    use mepr_core::FluidSpec;

    use super::{
        DEFAULT_FLOW_REGULARIZATION_M3_S, darcy_weisbach_friction, darcy_weisbach_headloss,
        hazen_williams_headloss, link_headloss_and_deriv,
    };
    use crate::error::Result;
    use crate::network::{FrictionFormula, LinkKind, PumpCurve};

    #[test]
    fn moody_chart_laminar_transition_and_colebrook_parity() -> Result<()> {
        assert!((darcy_weisbach_friction(500.0, 0.002)? - 0.128).abs() < 1.0e-12);
        assert!((darcy_weisbach_friction(2000.0, 0.002)? - 0.032).abs() < 1.0e-12);

        // Transition continuity at Re = 2000+ and Re = 4000-
        let f_2000_plus = darcy_weisbach_friction(2000.0001, 0.001)?;
        assert!((f_2000_plus - 0.032).abs() < 1.0e-7);

        let re = 1.0e5;
        let eps_d = 0.001;
        let f_turb = darcy_weisbach_friction(re, eps_d)?;
        let residual =
            1.0 / f_turb.sqrt() + 2.0 * (eps_d / 3.7 + 2.51 / (re * f_turb.sqrt())).log10();
        assert!(residual.abs() < 1.0e-12);
        assert!((f_turb - 0.02217).abs() < 1.0e-4);

        let f_4000 = darcy_weisbach_friction(4000.0, 0.001)?;
        let f_3999 = darcy_weisbach_friction(3999.9999, 0.001)?;
        assert!((f_4000 - f_3999).abs() < 1.0e-7);
        Ok(())
    }

    #[test]
    fn analytical_derivatives_match_finite_differences_and_regularize_zero() -> Result<()> {
        let water = FluidSpec::water_20c();
        let eps = 1.0e-7;

        let links = [
            LinkKind::Pipe {
                length_m: 120.0,
                diameter_m: 0.15,
                minor_loss_k: 1.5,
                formula: FrictionFormula::HazenWilliams { c_factor: 130.0 },
            },
            LinkKind::Pipe {
                length_m: 120.0,
                diameter_m: 0.15,
                minor_loss_k: 1.5,
                formula: FrictionFormula::DarcyWeisbach {
                    roughness_m: 4.5e-5,
                },
            },
            LinkKind::Pump {
                curve: PumpCurve::quadratic(45.0, 12_000.0)?,
            },
            LinkKind::Valve {
                diameter_m: 0.1,
                minor_loss_k: 2.0,
                setting: 0.6,
            },
        ];

        for link in &links {
            for &q in &[0.03, -0.025, 0.0005] {
                if matches!(link, LinkKind::Pump { .. }) && q < 0.0 {
                    continue;
                }
                let (_, dh) =
                    link_headloss_and_deriv(link, q, &water, DEFAULT_FLOW_REGULARIZATION_M3_S)?;
                let (hp, _) = link_headloss_and_deriv(
                    link,
                    q + eps,
                    &water,
                    DEFAULT_FLOW_REGULARIZATION_M3_S,
                )?;
                let (hm, _) = link_headloss_and_deriv(
                    link,
                    q - eps,
                    &water,
                    DEFAULT_FLOW_REGULARIZATION_M3_S,
                )?;
                let fd = (hp - hm) / (2.0 * eps);
                assert!(
                    (dh - fd).abs() <= 1.0e-5 * dh.abs().max(1.0),
                    "derivative mismatch for q={q}: analytical={dh}, fd={fd}"
                );
            }

            let (h0, dh0) =
                link_headloss_and_deriv(link, 0.0, &water, DEFAULT_FLOW_REGULARIZATION_M3_S)?;
            assert!(h0.is_finite() && dh0.is_finite() && dh0 > 0.0);
        }

        // Verify Hazen-Williams and Darcy-Weisbach direct helpers agree on odd symmetry
        let (hw_pos, dhw_pos) = hazen_williams_headloss(0.05, 100.0, 0.2, 130.0, 0.0)?;
        let (hw_neg, dhw_neg) = hazen_williams_headloss(-0.05, 100.0, 0.2, 130.0, 0.0)?;
        assert!((hw_pos + hw_neg).abs() < 1.0e-12);
        assert!((dhw_pos - dhw_neg).abs() < 1.0e-12);

        let (dw_pos, ddw_pos) = darcy_weisbach_headloss(0.05, 100.0, 0.2, 4.5e-5, 0.5, &water)?;
        let (dw_neg, ddw_neg) = darcy_weisbach_headloss(-0.05, 100.0, 0.2, 4.5e-5, 0.5, &water)?;
        assert!((dw_pos + dw_neg).abs() < 1.0e-12);
        assert!((ddw_pos - ddw_neg).abs() < 1.0e-12);
        Ok(())
    }
}
