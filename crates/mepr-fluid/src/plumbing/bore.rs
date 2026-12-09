//! Nominal bore selection by velocity and Darcy-Weisbach friction gradient.

use std::f64::consts::PI;

use super::types::PlumbingSizingConfig;
use crate::error::Result;
use crate::hydraulics::{GRAVITY_M_S2, darcy_weisbach_headloss};

/// Standard nominal bores `DN15` to `DN150` in millimeters; the nominal bore is used as the
/// internal diameter.
pub const NOMINAL_BORES_MM: [u16; 11] = [15, 20, 25, 32, 40, 50, 65, 80, 100, 125, 150];

/// Nominal bore in millimeters to internal diameter in meters.
pub(super) fn bore_diameter_m(nominal_dn_mm: u16) -> f64 {
    f64::from(nominal_dn_mm) * 1.0e-3
}

/// Result of selecting a nominal bore for one design flow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoreSelection {
    /// Selected (or, if none qualifies, largest) nominal bore in millimeters.
    pub nominal_dn_mm: u16,
    /// Darcy-Weisbach friction gradient at the selected bore in `Pa/m`.
    pub gradient_pa_per_m: f64,
    /// `true` when the selected bore meets both the velocity and gradient limits.
    pub within_limits: bool,
}

/// Selects the smallest nominal bore with velocity `<= max_velocity_m_s` and Darcy-Weisbach
/// gradient `<= max_friction_gradient_pa_per_m` for `flow_m3_s`.
///
/// Returns the largest bore with `within_limits == false` when none qualifies. Zero flow selects
/// `DN15`.
pub fn select_nominal_bore_dn(
    flow_m3_s: f64,
    config: &PlumbingSizingConfig,
) -> Result<BoreSelection> {
    let smallest = NOMINAL_BORES_MM[0];
    if flow_m3_s <= 0.0 {
        return Ok(BoreSelection {
            nominal_dn_mm: smallest,
            gradient_pa_per_m: 0.0,
            within_limits: true,
        });
    }
    let mut last = BoreSelection {
        nominal_dn_mm: smallest,
        gradient_pa_per_m: 0.0,
        within_limits: false,
    };
    for dn in NOMINAL_BORES_MM {
        let d_m = bore_diameter_m(dn);
        let velocity = flow_m3_s / (0.25 * PI * d_m * d_m);
        let (head_per_m, _) =
            darcy_weisbach_headloss(flow_m3_s, 1.0, d_m, config.roughness_m, 0.0, &config.fluid)?;
        let gradient = config.fluid.density_kg_m3 * GRAVITY_M_S2 * head_per_m.abs();
        let ok = velocity <= config.max_velocity_m_s
            && gradient <= config.max_friction_gradient_pa_per_m;
        last = BoreSelection {
            nominal_dn_mm: dn,
            gradient_pa_per_m: gradient,
            within_limits: ok,
        };
        if ok {
            return Ok(last);
        }
    }
    Ok(last)
}

#[cfg(test)]
mod tests {
    use super::select_nominal_bore_dn;
    use crate::error::Result;
    use crate::plumbing::PlumbingSizingConfig;

    /// Water at 20 C (`FluidSpec::water_20c`: rho 998.2 kg/m^3, mu 1.002e-3 Pa*s, so
    /// nu = 1.0038e-6 m^2/s), copper roughness 1.5e-6 m, limits 2.0 m/s and 400 Pa/m.
    ///
    /// Q = 1.0 L/s = 1.0e-3 m^3/s.
    /// - DN15: V = 5.66 m/s, DN20: 3.18, DN25: 2.04 m/s, all above 2.0 m/s.
    /// - DN32: A = 8.042e-4 m^2, V = 1.243 m/s, Re = 39,600, f = 0.0223 (Colebrook),
    ///   gradient = f/d * rho V^2 / 2 = 0.697 * 771.6 = 538 Pa/m > 400, rejected.
    /// - DN40: A = 1.2566e-3 m^2, V = 0.7958 m/s, Re = 0.7958 * 0.04 / 1.0038e-6 = 31,700,
    ///   e/D = 3.75e-5, Colebrook f = 0.02329, rho V^2 / 2 = 998.2 * 0.6333 / 2 = 316.1 Pa,
    ///   gradient = 0.02329 / 0.04 * 316.1 = 184 Pa/m <= 400, selected.
    #[test]
    fn one_litre_per_second_selects_dn40() -> Result<()> {
        let cfg = PlumbingSizingConfig::default();
        let sel = select_nominal_bore_dn(1.0e-3, &cfg)?;
        assert_eq!(sel.nominal_dn_mm, 40);
        assert!(sel.within_limits);
        assert!(
            (170.0..200.0).contains(&sel.gradient_pa_per_m),
            "gradient {} Pa/m",
            sel.gradient_pa_per_m
        );
        let v = 1.0e-3 / (0.25 * std::f64::consts::PI * 0.04 * 0.04);
        assert!((v - 0.7958).abs() < 1.0e-4);
        Ok(())
    }

    #[test]
    fn zero_flow_selects_smallest_bore_and_huge_flow_is_oversize() -> Result<()> {
        let cfg = PlumbingSizingConfig::default();
        let zero = select_nominal_bore_dn(0.0, &cfg)?;
        assert_eq!((zero.nominal_dn_mm, zero.within_limits), (15, true));
        // DN150 carries at most 2.0 m/s * 0.017671 m^2 = 0.0353 m^3/s; 1.0 m^3/s is far above.
        let huge = select_nominal_bore_dn(1.0, &cfg)?;
        assert_eq!((huge.nominal_dn_mm, huge.within_limits), (150, false));
        Ok(())
    }
}
