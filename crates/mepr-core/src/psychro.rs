//! ASHRAE Handbook Fundamentals (Chapter 1) psychrometric equations in SI units.

use serde::{Deserialize, Serialize};

use crate::error::{MeprError, check_finite, check_non_negative, check_positive, check_range};

/// Standard sea-level barometric pressure in pascals (`101 325 Pa`).
pub const STANDARD_ATMOSPHERIC_PA: f64 = 101_325.0;

const KELVIN_OFFSET: f64 = 273.15;
const MIN_TEMP_C: f64 = -100.0;
const MAX_TEMP_C: f64 = 200.0;
const HUMIDITY_RATIO_COEFF: f64 = 0.621_945;
const R_DA_J_PER_KG_K: f64 = 287.042;
const SPECIFIC_VOLUME_HUMIDITY_FACTOR: f64 = 1.607_858;

/// Complete thermodynamic state of moist air in canonical SI units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct MoistAirState {
    /// Dry-bulb temperature in degrees Celsius (`°C`).
    pub dry_bulb_c: f64,
    /// Relative humidity as a dimensionless fraction in `0.0..=1.0`.
    pub rel_humidity: f64,
    /// Total barometric pressure in pascals (`Pa`).
    pub pressure_pa: f64,
    /// Humidity ratio (`kg` water vapor per `kg` dry air).
    pub humidity_ratio: f64,
    /// Specific enthalpy in `kJ/kg` dry air.
    pub enthalpy_kj_per_kg: f64,
    /// Dew-point temperature in degrees Celsius (`°C`).
    pub dew_point_c: f64,
    /// Thermodynamic wet-bulb temperature in degrees Celsius (`°C`).
    pub wet_bulb_c: f64,
    /// Moist air mass density in `kg/m^3`.
    pub density_kg_m3: f64,
}

impl MoistAirState {
    /// Constructs a full [`MoistAirState`] from dry-bulb temperature (`°C`), relative humidity
    /// (`0.0..=1.0`), and total pressure (`Pa`).
    pub fn from_db_rh(t_c: f64, rh: f64, p_pa: f64) -> Result<Self, MeprError> {
        let humidity_ratio = humidity_ratio_from_rh(t_c, rh, p_pa)?;
        let enthalpy = enthalpy_kj_per_kg(t_c, humidity_ratio);
        let dew_point = dew_point_c(t_c, rh, p_pa)?;
        let wet_bulb = wet_bulb_c(t_c, rh, p_pa)?;
        let density_kg_m3 = moist_air_density_kg_m3(t_c, humidity_ratio, p_pa)?;

        Ok(Self {
            dry_bulb_c: t_c,
            rel_humidity: rh,
            pressure_pa: p_pa,
            humidity_ratio,
            enthalpy_kj_per_kg: enthalpy,
            dew_point_c: dew_point,
            wet_bulb_c: wet_bulb,
            density_kg_m3,
        })
    }
}

fn ln_pws_and_deriv_ice(t_c: f64) -> (f64, f64) {
    let t_k = t_c + KELVIN_OFFSET;
    let c1 = -5.674_535_9e3;
    let c2 = 6.392_524_7;
    let c3 = -9.677_843_0e-3;
    let c4 = 6.221_570_1e-7;
    let c5 = 2.074_782_5e-9;
    let c6 = -9.484_024_0e-13;
    let c7 = 4.163_501_9;

    let t2 = t_k * t_k;
    let t3 = t2 * t_k;
    let t4 = t3 * t_k;
    let ln_pws = c1 / t_k + c2 + c3 * t_k + c4 * t2 + c5 * t3 + c6 * t4 + c7 * t_k.ln();
    let d_ln_pws = -c1 / t2 + c3 + 2.0 * c4 * t_k + 3.0 * c5 * t2 + 4.0 * c6 * t3 + c7 / t_k;
    (ln_pws, d_ln_pws)
}

fn ln_pws_and_deriv_liquid(t_c: f64) -> (f64, f64) {
    let t_k = t_c + KELVIN_OFFSET;
    let c8 = -5.800_220_6e3;
    let c9 = 1.391_499_3;
    let c10 = -4.864_023_9e-2;
    let c11 = 4.176_476_8e-5;
    let c12 = -1.445_209_3e-8;
    let c13 = 6.545_967_3;

    let t2 = t_k * t_k;
    let t3 = t2 * t_k;
    let ln_pws = c8 / t_k + c9 + c10 * t_k + c11 * t2 + c12 * t3 + c13 * t_k.ln();
    let d_ln_pws = -c8 / t2 + c10 + 2.0 * c11 * t_k + 3.0 * c12 * t2 + c13 / t_k;
    (ln_pws, d_ln_pws)
}

fn ln_pws_and_deriv(t_c: f64) -> (f64, f64) {
    if t_c < 0.0 {
        ln_pws_and_deriv_ice(t_c)
    } else {
        ln_pws_and_deriv_liquid(t_c)
    }
}

/// Computes water vapor saturation pressure in pascals (`Pa`) using the ASHRAE Hyland-Wexler
/// correlations over ice (`-100..0 °C`) and liquid water (`0..=200 °C`).
pub fn saturation_vapor_pressure_pa(t_c: f64) -> Result<f64, MeprError> {
    check_range(t_c, MIN_TEMP_C, MAX_TEMP_C, "t_c")?;
    let (ln_pws, _) = ln_pws_and_deriv(t_c);
    Ok(ln_pws.exp())
}

/// Computes humidity ratio `W` (`kg/kg` dry air) from dry-bulb temperature (`°C`), relative
/// humidity (`0.0..=1.0`), and total pressure (`Pa`).
pub fn humidity_ratio_from_rh(t_c: f64, rh: f64, p_pa: f64) -> Result<f64, MeprError> {
    check_range(rh, 0.0, 1.0, "rh")?;
    check_positive(p_pa, "p_pa")?;
    let p_ws = saturation_vapor_pressure_pa(t_c)?;
    let p_w = rh * p_ws;
    if p_w >= p_pa {
        return Err(MeprError::OutOfRange(format!(
            "water vapor partial pressure ({p_w} Pa) must be less than total pressure ({p_pa} Pa)"
        )));
    }
    Ok(HUMIDITY_RATIO_COEFF * p_w / (p_pa - p_w))
}

/// Computes moist air specific enthalpy `h` in `kJ/kg` dry air from dry-bulb temperature (`°C`)
/// and humidity ratio `w` (`kg/kg`).
#[must_use]
pub fn enthalpy_kj_per_kg(t_c: f64, w: f64) -> f64 {
    1.006 * t_c + w * (2501.0 + 1.86 * t_c)
}

/// Computes moist air specific volume `v` in `m^3/kg` dry air from dry-bulb temperature (`°C`),
/// humidity ratio `w` (`kg/kg`), and total pressure (`Pa`).
pub fn specific_volume_m3_per_kg(t_c: f64, w: f64, p_pa: f64) -> Result<f64, MeprError> {
    check_finite(t_c, "t_c")?;
    let t_k = t_c + KELVIN_OFFSET;
    if t_k <= 0.0 {
        return Err(MeprError::OutOfRange(format!(
            "temperature ({t_c} C) must exceed absolute zero (-273.15 C)"
        )));
    }
    check_non_negative(w, "w")?;
    check_positive(p_pa, "p_pa")?;
    Ok(R_DA_J_PER_KG_K * t_k * (1.0 + SPECIFIC_VOLUME_HUMIDITY_FACTOR * w) / p_pa)
}

/// Computes moist air mass density `(1 + w) / v` in `kg/m^3` from dry-bulb temperature (`°C`),
/// humidity ratio `w` (`kg/kg`), and total pressure (`Pa`).
pub fn moist_air_density_kg_m3(t_c: f64, w: f64, p_pa: f64) -> Result<f64, MeprError> {
    let v = specific_volume_m3_per_kg(t_c, w, p_pa)?;
    Ok((1.0 + w) / v)
}

/// Computes dew-point (or frost-point below `0 °C`) temperature in degrees Celsius (`°C`) by
/// safeguarded Newton-bisection inversion of `saturation_vapor_pressure_pa(t_dp) == p_w`.
pub fn dew_point_c(t_c: f64, rh: f64, p_pa: f64) -> Result<f64, MeprError> {
    check_range(rh, 0.0, 1.0, "rh")?;
    check_positive(p_pa, "p_pa")?;
    let p_ws = saturation_vapor_pressure_pa(t_c)?;
    let p_w = rh * p_ws;
    if p_w >= p_pa {
        return Err(MeprError::OutOfRange(format!(
            "water vapor partial pressure ({p_w} Pa) must be less than total pressure ({p_pa} Pa)"
        )));
    }
    if rh <= 0.0 {
        return Err(MeprError::OutOfRange(
            "dew point is undefined when relative humidity is 0".to_string(),
        ));
    }
    if rh >= 1.0 {
        return Ok(t_c);
    }

    let ln_pw = p_w.ln();
    let (ln_pws_min, _) = ln_pws_and_deriv_ice(MIN_TEMP_C);
    if ln_pw < ln_pws_min {
        return Err(MeprError::OutOfRange(format!(
            "vapor pressure ({p_w} Pa) yields dew point below {MIN_TEMP_C} C"
        )));
    }

    let (ln_pws_ice_0, _) = ln_pws_and_deriv_ice(0.0);
    let (ln_pws_liq_0, _) = ln_pws_and_deriv_liquid(0.0);
    if ln_pw > ln_pws_ice_0 && ln_pw < ln_pws_liq_0 {
        return Ok(0.0);
    }

    let (mut lo, mut hi, use_ice) = if ln_pw >= ln_pws_liq_0 {
        (0.0, t_c, false)
    } else {
        (MIN_TEMP_C, t_c.min(0.0), true)
    };

    let mut t = 0.5 * (lo + hi);
    for _ in 0..80 {
        let (f_val, df) = if use_ice {
            ln_pws_and_deriv_ice(t)
        } else {
            ln_pws_and_deriv_liquid(t)
        };
        let err = f_val - ln_pw;
        if err.abs() < 1.0e-12 || (hi - lo) < 1.0e-11 {
            return Ok(t);
        }
        if err < 0.0 {
            lo = t;
        } else {
            hi = t;
        }
        let next = if df > 0.0 {
            t - err / df
        } else {
            0.5 * (lo + hi)
        };
        t = if next > lo && next < hi {
            next
        } else {
            0.5 * (lo + hi)
        };
    }

    Err(MeprError::ConvergenceFailed(format!(
        "dew_point_c failed to converge for t_c={t_c}, rh={rh}, p_pa={p_pa}"
    )))
}

fn humidity_ratio_from_wb_branch(t_c: f64, t_wb: f64, p_pa: f64, use_ice: bool) -> Option<f64> {
    let (ln_pws, _) = if use_ice {
        ln_pws_and_deriv_ice(t_wb)
    } else {
        ln_pws_and_deriv_liquid(t_wb)
    };
    let p_ws_wb = ln_pws.exp();
    if !p_ws_wb.is_finite() || p_ws_wb >= p_pa {
        return None;
    }
    let ws_wb = HUMIDITY_RATIO_COEFF * p_ws_wb / (p_pa - p_ws_wb);
    if use_ice {
        let denom = 2830.0 + 1.86 * t_c - 2.1 * t_wb;
        if denom <= 0.0 {
            return None;
        }
        Some(((2830.0 - 0.24 * t_wb) * ws_wb - 1.006 * (t_c - t_wb)) / denom)
    } else {
        let denom = 2501.0 + 1.86 * t_c - 4.186 * t_wb;
        if denom <= 0.0 {
            return None;
        }
        Some(((2501.0 - 2.326 * t_wb) * ws_wb - 1.006 * (t_c - t_wb)) / denom)
    }
}

/// Computes thermodynamic wet-bulb temperature in degrees Celsius (`°C`) by exact bisection
/// inversion of the ASHRAE psychrometric energy and mass balance.
pub fn wet_bulb_c(t_c: f64, rh: f64, p_pa: f64) -> Result<f64, MeprError> {
    let w_target = humidity_ratio_from_rh(t_c, rh, p_pa)?;
    if rh >= 1.0 {
        return Ok(t_c);
    }

    let (mut lo, mut hi, use_ice) = if t_c >= 0.0 {
        match humidity_ratio_from_wb_branch(t_c, 0.0, p_pa, false) {
            Some(w_zero) if w_zero <= w_target => (0.0, t_c, false),
            _ => (MIN_TEMP_C, 0.0, true),
        }
    } else {
        (MIN_TEMP_C, t_c, true)
    };

    if use_ice {
        match humidity_ratio_from_wb_branch(t_c, lo, p_pa, true) {
            Some(w_min) if w_min <= w_target => {}
            _ => {
                return Err(MeprError::OutOfRange(format!(
                    "wet-bulb temperature < {MIN_TEMP_C} C for t_c={t_c}, rh={rh}, p_pa={p_pa}"
                )));
            }
        }
    }

    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        match humidity_ratio_from_wb_branch(t_c, mid, p_pa, use_ice) {
            Some(w_mid) if w_mid < w_target => lo = mid,
            _ => hi = mid,
        }
        if (hi - lo) < 1.0e-11 {
            let t_wb = 0.5 * (lo + hi);
            return match humidity_ratio_from_wb_branch(t_c, t_wb, p_pa, use_ice) {
                Some(w_final) if (w_final - w_target).abs() < 1.0e-6 => Ok(t_wb),
                _ => Err(MeprError::ConvergenceFailed(format!(
                    "wet_bulb_c failed psychrometric balance for t_c={t_c}, rh={rh}, p_pa={p_pa}"
                ))),
            };
        }
    }

    Err(MeprError::ConvergenceFailed(format!(
        "wet_bulb_c failed to converge for t_c={t_c}, rh={rh}, p_pa={p_pa}"
    )))
}

#[cfg(test)]
mod tests {
    use super::{
        MoistAirState, STANDARD_ATMOSPHERIC_PA, dew_point_c, enthalpy_kj_per_kg,
        humidity_ratio_from_rh, moist_air_density_kg_m3, saturation_vapor_pressure_pa,
        specific_volume_m3_per_kg, wet_bulb_c,
    };
    use crate::error::MeprError;

    #[test]
    fn ashrae_standard_table_parity_at_25c_50rh() -> Result<(), MeprError> {
        let t_c = 25.0;
        let rh = 0.50;
        let p_pa = STANDARD_ATMOSPHERIC_PA;

        let p_ws = saturation_vapor_pressure_pa(t_c)?;
        let w = humidity_ratio_from_rh(t_c, rh, p_pa)?;
        let h = enthalpy_kj_per_kg(t_c, w);
        let v = specific_volume_m3_per_kg(t_c, w, p_pa)?;
        let rho = moist_air_density_kg_m3(t_c, w, p_pa)?;
        let t_dp = dew_point_c(t_c, rh, p_pa)?;
        let t_wb = wet_bulb_c(t_c, rh, p_pa)?;

        assert!((p_ws - 3169.2).abs() < 1.0);
        assert!((w - 0.009_91).abs() < 5.0e-5);
        assert!((h - 50.3).abs() < 0.1);
        assert!((v - 0.858).abs() < 1.0e-3);
        assert!((rho - 1.177).abs() < 1.0e-3);
        assert!((t_dp - 13.86).abs() < 0.02);
        assert!((t_wb - 17.8).abs() < 0.12);

        let state = MoistAirState::from_db_rh(t_c, rh, p_pa)?;
        assert!((state.dry_bulb_c - t_c).abs() < 1.0e-12);
        assert!((state.rel_humidity - rh).abs() < 1.0e-12);
        assert!((state.pressure_pa - p_pa).abs() < 1.0e-12);
        assert!((state.humidity_ratio - w).abs() < 1.0e-12);
        assert!((state.enthalpy_kj_per_kg - h).abs() < 1.0e-12);
        assert!((state.dew_point_c - t_dp).abs() < 1.0e-12);
        assert!((state.wet_bulb_c - t_wb).abs() < 1.0e-12);
        assert!((state.density_kg_m3 - rho).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn ashrae_ice_saturated_and_elevated_regimes() -> Result<(), MeprError> {
        // Sub-zero over ice: ASHRAE Fundamentals Table 2 (-20 C -> 103.26 Pa)
        let p_ws_ice = saturation_vapor_pressure_pa(-20.0)?;
        assert!((p_ws_ice - 103.26).abs() < 0.05);

        let subzero = MoistAirState::from_db_rh(-10.0, 0.60, STANDARD_ATMOSPHERIC_PA)?;
        assert!(subzero.dew_point_c < subzero.wet_bulb_c);
        assert!(subzero.wet_bulb_c < subzero.dry_bulb_c);

        // Positive dry-bulb with sub-zero wet-bulb (5 C, 30% RH -> Twb ~ -0.575 C)
        let crossover = MoistAirState::from_db_rh(5.0, 0.30, STANDARD_ATMOSPHERIC_PA)?;
        assert!((crossover.wet_bulb_c - (-0.575)).abs() < 0.01);
        assert!((crossover.dew_point_c - (-9.920)).abs() < 0.01);

        // Saturated air: T_dp == T_wb == T_db
        let sat = MoistAirState::from_db_rh(20.0, 1.0, STANDARD_ATMOSPHERIC_PA)?;
        assert!((sat.dew_point_c - 20.0).abs() < 1.0e-9);
        assert!((sat.wet_bulb_c - 20.0).abs() < 1.0e-9);

        // High-temperature unsaturated air above normal boiling point (120 C, 20% RH)
        let hot = MoistAirState::from_db_rh(120.0, 0.20, STANDARD_ATMOSPHERIC_PA)?;
        let p_ws_hot = saturation_vapor_pressure_pa(hot.dew_point_c)?;
        let p_w_hot = 0.20 * saturation_vapor_pressure_pa(120.0)?;
        assert!((p_ws_hot - p_w_hot).abs() / p_w_hot < 1.0e-9);
        assert!(hot.wet_bulb_c < 100.0);

        // Zero-RH still has a finite wet-bulb temperature
        let twb_dry = wet_bulb_c(25.0, 0.0, STANDARD_ATMOSPHERIC_PA)?;
        assert!((twb_dry - 8.271).abs() < 0.01);
        Ok(())
    }

    #[test]
    fn psychro_rejects_invalid_and_out_of_range_inputs() {
        assert!(matches!(
            saturation_vapor_pressure_pa(-100.1),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            saturation_vapor_pressure_pa(200.1),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            saturation_vapor_pressure_pa(f64::NAN),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            humidity_ratio_from_rh(25.0, 1.05, STANDARD_ATMOSPHERIC_PA),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            humidity_ratio_from_rh(25.0, 0.5, 0.0),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            humidity_ratio_from_rh(100.0, 1.0, STANDARD_ATMOSPHERIC_PA),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            dew_point_c(25.0, 0.0, STANDARD_ATMOSPHERIC_PA),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            MoistAirState::from_db_rh(25.0, 0.0, STANDARD_ATMOSPHERIC_PA),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            specific_volume_m3_per_kg(-273.15, 0.0, STANDARD_ATMOSPHERIC_PA),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            specific_volume_m3_per_kg(20.0, -0.001, STANDARD_ATMOSPHERIC_PA),
            Err(MeprError::InvalidParameter(_))
        ));
    }
}
