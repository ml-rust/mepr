//! Thermophysical fluid specifications, pipe roughness models, and Darcy-Weisbach friction.

use std::f64::consts::LN_10;

use serde::{Deserialize, Serialize};

use crate::error::{MeprError, check_finite, check_non_empty, check_non_negative, check_positive};

const LAMINAR_RE_LIMIT: f64 = 2300.0;

/// Thermophysical properties of an incompressible or low-Mach Newtonian fluid in SI units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FluidSpec {
    /// Human-readable fluid name.
    pub name: String,
    /// Mass density in `kg/m^3` (`> 0`).
    pub density_kg_m3: f64,
    /// Dynamic viscosity in `Pa*s` (`> 0`).
    pub dynamic_viscosity_pa_s: f64,
    /// Isobaric specific heat capacity in `J/(kg*K)` (`> 0`).
    pub specific_heat_j_per_kg_k: f64,
}

impl FluidSpec {
    /// Creates and validates a custom [`FluidSpec`] in canonical SI units.
    pub fn new(
        name: impl Into<String>,
        density_kg_m3: f64,
        dynamic_viscosity_pa_s: f64,
        specific_heat_j_per_kg_k: f64,
    ) -> Result<Self, MeprError> {
        let spec = Self {
            name: name.into(),
            density_kg_m3,
            dynamic_viscosity_pa_s,
            specific_heat_j_per_kg_k,
        };
        spec.validate()?;
        Ok(spec)
    }

    /// Validates that `name` is non-empty and all physical properties are finite and positive.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.name, "name")?;
        check_positive(self.density_kg_m3, "density_kg_m3")?;
        check_positive(self.dynamic_viscosity_pa_s, "dynamic_viscosity_pa_s")?;
        check_positive(self.specific_heat_j_per_kg_k, "specific_heat_j_per_kg_k")?;
        Ok(())
    }

    /// Returns kinematic viscosity `nu = mu / rho` in `m^2/s`.
    pub fn kinematic_viscosity_m2_s(&self) -> Result<f64, MeprError> {
        self.validate()?;
        Ok(self.dynamic_viscosity_pa_s / self.density_kg_m3)
    }

    /// Liquid water at `20 °C` and `101 325 Pa`.
    #[must_use]
    pub fn water_20c() -> Self {
        Self {
            name: "Water 20 C".to_string(),
            density_kg_m3: 998.2,
            dynamic_viscosity_pa_s: 1.002e-3,
            specific_heat_j_per_kg_k: 4184.0,
        }
    }

    /// Chilled water supply at `7 °C` and `101 325 Pa`.
    #[must_use]
    pub fn chilled_water_7c() -> Self {
        Self {
            name: "Chilled Water 7 C".to_string(),
            density_kg_m3: 999.9,
            dynamic_viscosity_pa_s: 1.428e-3,
            specific_heat_j_per_kg_k: 4198.0,
        }
    }

    /// Dry air at `20 °C` and `101 325 Pa`.
    #[must_use]
    pub fn air_20c() -> Self {
        Self {
            name: "Air 20 C".to_string(),
            density_kg_m3: 1.204,
            dynamic_viscosity_pa_s: 1.825e-5,
            specific_heat_j_per_kg_k: 1006.0,
        }
    }
}

/// Pipe wall roughness specification providing both Darcy-Weisbach absolute roughness and
/// Hazen-Williams coefficient.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum PipeRoughness {
    /// Commercial steel pipe (`epsilon = 4.5e-5 m`, Hazen-Williams `C = 120`).
    Steel,
    /// Drawn copper tubing (`epsilon = 1.5e-6 m`, Hazen-Williams `C = 150`).
    Copper,
    /// Smooth PVC or CPVC pipe (`epsilon = 1.5e-6 m`, Hazen-Williams `C = 150`).
    Pvc,
    /// Ductile iron pipe (`epsilon = 2.5e-4 m`, Hazen-Williams `C = 130`).
    DuctileIron,
    /// User-defined pipe roughness and Hazen-Williams coefficient.
    Custom {
        /// Absolute Darcy-Weisbach roughness height in meters (`>= 0`).
        roughness_m: f64,
        /// Hazen-Williams `C` factor (`> 0`).
        hazen_williams_c: f64,
    },
}

impl PipeRoughness {
    /// Returns the absolute Darcy-Weisbach roughness `epsilon` in meters (`m`).
    #[must_use]
    pub const fn epsilon_m(&self) -> f64 {
        match *self {
            Self::Steel => 4.5e-5,
            Self::Copper | Self::Pvc => 1.5e-6,
            Self::DuctileIron => 2.5e-4,
            Self::Custom { roughness_m, .. } => roughness_m,
        }
    }

    /// Returns the dimensionless Hazen-Williams roughness coefficient `C`.
    #[must_use]
    pub const fn c_factor(&self) -> f64 {
        match *self {
            Self::Steel => 120.0,
            Self::Copper | Self::Pvc => 150.0,
            Self::DuctileIron => 130.0,
            Self::Custom {
                hazen_williams_c, ..
            } => hazen_williams_c,
        }
    }

    /// Validates that roughness height is finite and `>= 0`, and Hazen-Williams `C` is `> 0`.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_negative(self.epsilon_m(), "roughness_m")?;
        check_positive(self.c_factor(), "hazen_williams_c")?;
        Ok(())
    }
}

/// Computes the dimensionless Reynolds number `Re = rho * |v| * D / mu` for flow in a circular
/// conduit of diameter `diameter_m`.
pub fn reynolds_number(
    velocity_m_s: f64,
    diameter_m: f64,
    fluid: &FluidSpec,
) -> Result<f64, MeprError> {
    check_finite(velocity_m_s, "velocity_m_s")?;
    check_positive(diameter_m, "diameter_m")?;
    fluid.validate()?;
    Ok(fluid.density_kg_m3 * velocity_m_s.abs() * diameter_m / fluid.dynamic_viscosity_pa_s)
}

/// Computes the Darcy-Weisbach friction factor `f` from Reynolds number and relative roughness
/// `epsilon / D`.
///
/// Uses exact Hagen-Poiseuille laminar flow `64 / Re` for `Re < 2300` and solves the implicit
/// Colebrook-White equation via Newton-Raphson initialized from the explicit Swamee-Jain
/// correlation for `Re >= 2300`.
pub fn swamee_jain_friction(reynolds: f64, rel_roughness: f64) -> Result<f64, MeprError> {
    check_positive(reynolds, "reynolds")?;
    check_non_negative(rel_roughness, "rel_roughness")?;
    if rel_roughness >= 1.0 {
        return Err(MeprError::OutOfRange(format!(
            "rel_roughness must be < 1.0, got {rel_roughness}"
        )));
    }

    if reynolds < LAMINAR_RE_LIMIT {
        return Ok(64.0 / reynolds);
    }

    let arg0 = rel_roughness / 3.7 + 5.74 / reynolds.powf(0.9);
    let denom0 = arg0.log10();
    let f0 = 0.25 / (denom0 * denom0);
    if !f0.is_finite() || f0 <= 0.0 {
        return Err(MeprError::ConvergenceFailed(format!(
            "invalid Swamee-Jain seed for reynolds={reynolds}, rel_roughness={rel_roughness}"
        )));
    }

    let a = rel_roughness / 3.7;
    let b = 2.51 / reynolds;
    let mut x = 1.0 / f0.sqrt();

    for _ in 0..32 {
        let arg = a + b * x;
        if !arg.is_finite() || arg <= 0.0 {
            return Err(MeprError::ConvergenceFailed(format!(
                "Colebrook-White arg <= 0 at reynolds={reynolds}, rel_roughness={rel_roughness}"
            )));
        }
        let g = x + 2.0 * arg.log10();
        let dg = 1.0 + 2.0 * b / (LN_10 * arg);
        let dx = g / dg;
        x -= dx;
        if x.is_finite() && x > 0.0 && dx.abs() <= 1.0e-13 * x {
            return Ok(1.0 / (x * x));
        }
    }

    Err(MeprError::ConvergenceFailed(format!(
        "Colebrook-White failed to converge for reynolds={reynolds}, rel_roughness={rel_roughness}"
    )))
}

#[cfg(test)]
mod tests {
    use super::{FluidSpec, PipeRoughness, reynolds_number, swamee_jain_friction};
    use crate::error::MeprError;

    #[test]
    fn moody_chart_laminar_and_turbulent_friction_parity() -> Result<(), MeprError> {
        let f_lam = swamee_jain_friction(1000.0, 0.001)?;
        assert!((f_lam - 0.064).abs() < 1.0e-12);

        let re = 1.0e5;
        let eps_d = 0.001;
        let f_turb = swamee_jain_friction(re, eps_d)?;
        assert!((f_turb - 0.0222).abs() < 1.0e-4);

        // Verify exact Colebrook-White implicit identity
        let residual =
            1.0 / f_turb.sqrt() + 2.0 * (eps_d / 3.7 + 2.51 / (re * f_turb.sqrt())).log10();
        assert!(residual.abs() < 1.0e-11);

        // Smooth turbulent pipe (eps/D = 0) and fully rough pipe
        let f_smooth = swamee_jain_friction(1.0e5, 0.0)?;
        let res_smooth = 1.0 / f_smooth.sqrt() + 2.0 * (2.51 / (1.0e5 * f_smooth.sqrt())).log10();
        assert!(res_smooth.abs() < 1.0e-11);
        assert!((f_smooth - 0.017_99).abs() < 1.0e-4);

        let f_rough = swamee_jain_friction(1.0e7, 0.05)?;
        assert!((f_rough - 0.071_55).abs() < 1.0e-4);
        Ok(())
    }

    #[test]
    fn fluid_presets_reynolds_and_pipe_roughness() -> Result<(), MeprError> {
        let water = FluidSpec::water_20c();
        let chw = FluidSpec::chilled_water_7c();
        let air = FluidSpec::air_20c();
        water.validate()?;
        chw.validate()?;
        air.validate()?;

        let nu_water = water.kinematic_viscosity_m2_s()?;
        assert!((nu_water - 1.002e-3 / 998.2).abs() < 1.0e-12);

        let re_pos = reynolds_number(2.0, 0.05, &water)?;
        let re_neg = reynolds_number(-2.0, 0.05, &water)?;
        assert!((re_pos - re_neg).abs() < 1.0e-12);
        assert!((re_pos - 99_620.758_5).abs() < 0.01);

        assert!((PipeRoughness::Steel.epsilon_m() - 4.5e-5).abs() < 1.0e-12);
        assert!((PipeRoughness::Steel.c_factor() - 120.0).abs() < 1.0e-12);
        assert!((PipeRoughness::Copper.epsilon_m() - 1.5e-6).abs() < 1.0e-12);
        assert!((PipeRoughness::Copper.c_factor() - 150.0).abs() < 1.0e-12);
        assert!((PipeRoughness::Pvc.epsilon_m() - 1.5e-6).abs() < 1.0e-12);
        assert!((PipeRoughness::Pvc.c_factor() - 150.0).abs() < 1.0e-12);
        assert!((PipeRoughness::DuctileIron.epsilon_m() - 2.5e-4).abs() < 1.0e-12);
        assert!((PipeRoughness::DuctileIron.c_factor() - 130.0).abs() < 1.0e-12);

        let custom = PipeRoughness::Custom {
            roughness_m: 1.0e-4,
            hazen_williams_c: 135.0,
        };
        custom.validate()?;
        assert!((custom.epsilon_m() - 1.0e-4).abs() < 1.0e-12);
        assert!((custom.c_factor() - 135.0).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn fluid_rejects_invalid_inputs() {
        assert!(matches!(
            FluidSpec::new("", 1000.0, 1.0e-3, 4180.0),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            FluidSpec::new("bad", 0.0, 1.0e-3, 4180.0),
            Err(MeprError::InvalidParameter(_))
        ));
        let bad_custom = PipeRoughness::Custom {
            roughness_m: -1.0e-5,
            hazen_williams_c: 120.0,
        };
        assert!(matches!(
            bad_custom.validate(),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            reynolds_number(1.0, 0.0, &FluidSpec::water_20c()),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            swamee_jain_friction(0.0, 0.001),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            swamee_jain_friction(1.0e4, -0.01),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            swamee_jain_friction(1.0e4, 1.0),
            Err(MeprError::OutOfRange(_))
        ));
    }
}
