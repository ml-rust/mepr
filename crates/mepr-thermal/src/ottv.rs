//! Config-driven Overall Thermal Transfer Value (OTTV) and Roof Thermal Transfer Value (RTTV)
//! compliance evaluator loading regional coefficients from JSON packs.

use mepr_core::MeprError;
use serde::{Deserialize, Serialize};

use crate::envelope::{GlazingKind, ZoneEnvelope};
use crate::validate::{check_non_empty, check_non_negative, check_positive, check_range};

const TROPICAL_REFERENCE_JSON: &str = include_str!("../packs/tropical-ottv-reference.json");
const TEMPERATE_REFERENCE_JSON: &str = include_str!("../packs/temperate-ashrae-reference.json");

/// Eight-sector compass orientation used to look up solar factors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CompassDirection {
    /// North (`337.5..360` or `0..22.5` deg).
    North,
    /// Northeast (`22.5..67.5` deg).
    NorthEast,
    /// East (`67.5..112.5` deg).
    East,
    /// Southeast (`112.5..157.5` deg).
    SouthEast,
    /// South (`157.5..202.5` deg).
    South,
    /// Southwest (`202.5..247.5` deg).
    SouthWest,
    /// West (`247.5..292.5` deg).
    West,
    /// Northwest (`292.5..337.5` deg).
    NorthWest,
}

impl CompassDirection {
    /// Maps an azimuth in degrees clockwise from North (`0` = N, `90` = E, `180` = S, `270` = W)
    /// to the nearest eight-point compass sector.
    pub fn from_azimuth_deg(azimuth_deg: f64) -> Result<Self, MeprError> {
        check_range(azimuth_deg, 0.0, 360.0, "azimuth_deg")?;
        let wrapped = azimuth_deg.rem_euclid(360.0);
        let octant = ((wrapped + 22.5) / 45.0).floor() as usize % 8;
        Ok(match octant {
            0 => Self::North,
            1 => Self::NorthEast,
            2 => Self::East,
            3 => Self::SouthEast,
            4 => Self::South,
            5 => Self::SouthWest,
            6 => Self::West,
            _ => Self::NorthWest,
        })
    }
}

/// Solar factor (`W/m^2` or dimensionless orientation correction) keyed by compass direction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OrientationSolarFactors {
    /// North-facing solar factor.
    pub north: f64,
    /// Northeast-facing solar factor.
    pub northeast: f64,
    /// East-facing solar factor.
    pub east: f64,
    /// Southeast-facing solar factor.
    pub southeast: f64,
    /// South-facing solar factor.
    pub south: f64,
    /// Southwest-facing solar factor.
    pub southwest: f64,
    /// West-facing solar factor.
    pub west: f64,
    /// Northwest-facing solar factor.
    pub northwest: f64,
    /// Optional horizontal skylight/roof solar factor.
    #[serde(default)]
    pub roof_horizontal: Option<f64>,
}

impl OrientationSolarFactors {
    /// Validates that all compass solar factors are finite and non-negative.
    pub fn validate(&self) -> Result<(), MeprError> {
        for (field, val) in [
            ("north", self.north),
            ("northeast", self.northeast),
            ("east", self.east),
            ("southeast", self.southeast),
            ("south", self.south),
            ("southwest", self.southwest),
            ("west", self.west),
            ("northwest", self.northwest),
        ] {
            check_non_negative(val, field)?;
        }
        if let Some(roof) = self.roof_horizontal {
            check_non_negative(roof, "roof_horizontal")?;
        }
        Ok(())
    }

    /// Returns the solar factor for a [`CompassDirection`].
    #[must_use]
    pub const fn for_direction(&self, direction: CompassDirection) -> f64 {
        match direction {
            CompassDirection::North => self.north,
            CompassDirection::NorthEast => self.northeast,
            CompassDirection::East => self.east,
            CompassDirection::SouthEast => self.southeast,
            CompassDirection::South => self.south,
            CompassDirection::SouthWest => self.southwest,
            CompassDirection::West => self.west,
            CompassDirection::NorthWest => self.northwest,
        }
    }

    /// Looks up the solar factor for the compass sector nearest to `azimuth_deg`.
    pub fn for_azimuth_deg(&self, azimuth_deg: f64) -> Result<f64, MeprError> {
        self.validate()?;
        let dir = CompassDirection::from_azimuth_deg(azimuth_deg)?;
        Ok(self.for_direction(dir))
    }
}

/// Config-driven OTTV/RTTV calculation parameters loaded from JSON without hardcoded code enums.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OttvConfig {
    /// Optional standard, baseline, or jurisdiction profile label.
    #[serde(default)]
    pub label: Option<String>,
    /// Opaque wall/roof conduction weighting coefficient (`>= 0`).
    pub alpha_conduction: f64,
    /// Fenestration conduction weighting coefficient (`>= 0`).
    pub alpha_fenestration_conduction: f64,
    /// Fenestration solar transmission weighting coefficient (`>= 0`).
    pub alpha_solar: f64,
    /// Equivalent temperature difference `TD_eq` for opaque walls in kelvins (`K`).
    pub td_eq: f64,
    /// Air-to-air design temperature difference `dT` across fenestration in kelvins (`K`).
    pub dt_fenestration: f64,
    /// Solar factors `SF` by compass orientation (`W/m^2` or dimensionless CF).
    pub sf_by_orientation: OrientationSolarFactors,
    /// Maximum allowable Overall Thermal Transfer Value (OTTV) in `W/m^2` (`> 0`).
    pub max_ottv: f64,
    /// Maximum allowable Roof Thermal Transfer Value (RTTV) in `W/m^2` (`> 0`).
    pub max_rttv: f64,
    /// Optional roof equivalent temperature difference override in kelvins (`K`; defaults to `td_eq`).
    #[serde(default)]
    pub roof_td_eq: Option<f64>,
    /// Optional skylight temperature difference override in kelvins (`K`; defaults to `dt_fenestration`).
    #[serde(default)]
    pub roof_dt_fenestration: Option<f64>,
    /// Optional skylight solar weighting override (defaults to `alpha_solar`).
    #[serde(default)]
    pub roof_alpha_solar: Option<f64>,
    /// Optional horizontal skylight solar factor override.
    #[serde(default)]
    pub roof_solar_factor: Option<f64>,
    /// When `true`, multiplies opaque conduction terms by each surface's `solar_absorptance`.
    #[serde(default)]
    pub use_wall_solar_absorptance: bool,
}

impl OttvConfig {
    /// Parses an [`OttvConfig`] from JSON and validates all coefficients and thresholds.
    pub fn from_json_str(json: &str) -> Result<Self, MeprError> {
        let cfg: Self = serde_json::from_str(json)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Validates and serializes this [`OttvConfig`] to a JSON string.
    pub fn to_json_string(&self) -> Result<String, MeprError> {
        self.validate()?;
        Ok(serde_json::to_string(self)?)
    }

    /// Loads the bundled generic tropical OTTV/RTTV reference configuration from JSON.
    pub fn tropical_reference() -> Result<Self, MeprError> {
        Self::from_json_str(TROPICAL_REFERENCE_JSON)
    }

    /// Loads the bundled generic temperate ASHRAE-style OTTV/RTTV reference configuration from JSON.
    pub fn temperate_reference() -> Result<Self, MeprError> {
        Self::from_json_str(TEMPERATE_REFERENCE_JSON)
    }

    /// Validates all OTTV/RTTV coefficients, solar factors, and compliance limits.
    pub fn validate(&self) -> Result<(), MeprError> {
        if let Some(label) = &self.label {
            check_non_empty(label, "label")?;
        }
        check_non_negative(self.alpha_conduction, "alpha_conduction")?;
        check_non_negative(
            self.alpha_fenestration_conduction,
            "alpha_fenestration_conduction",
        )?;
        check_non_negative(self.alpha_solar, "alpha_solar")?;
        check_non_negative(self.td_eq, "td_eq")?;
        check_non_negative(self.dt_fenestration, "dt_fenestration")?;
        self.sf_by_orientation.validate()?;
        check_positive(self.max_ottv, "max_ottv")?;
        check_positive(self.max_rttv, "max_rttv")?;
        if let Some(v) = self.roof_td_eq {
            check_non_negative(v, "roof_td_eq")?;
        }
        if let Some(v) = self.roof_dt_fenestration {
            check_non_negative(v, "roof_dt_fenestration")?;
        }
        if let Some(v) = self.roof_alpha_solar {
            check_non_negative(v, "roof_alpha_solar")?;
        }
        if let Some(v) = self.roof_solar_factor {
            check_non_negative(v, "roof_solar_factor")?;
        }
        Ok(())
    }
}

/// Roof Thermal Transfer Value (RTTV) component breakdown and compliance result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RttvReport {
    /// Total gross roof area (`opaque_roof + skylight`) in `m^2`.
    pub gross_roof_area_m2: f64,
    /// Skylight-to-roof ratio (`SRR = skylight_area / gross_roof_area`).
    pub srr: f64,
    /// Opaque roof conduction contribution in `W/m^2`.
    pub roof_conduction_w_m2: f64,
    /// Skylight conduction contribution in `W/m^2`.
    pub skylight_conduction_w_m2: f64,
    /// Skylight solar transmission contribution in `W/m^2`.
    pub solar_w_m2: f64,
    /// Total RTTV in `W/m^2`.
    pub total_rttv_w_m2: f64,
    /// Maximum permitted RTTV threshold in `W/m^2`.
    pub max_rttv_w_m2: f64,
    /// `true` when `total_rttv_w_m2 <= max_rttv_w_m2`.
    pub passed: bool,
}

/// Overall Thermal Transfer Value (OTTV) breakdown, optional RTTV report, and compliance result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OttvReport {
    /// Optional profile label copied from [`OttvConfig::label`].
    pub label: Option<String>,
    /// Total gross wall area (`opaque_wall + window`) in `m^2`.
    pub gross_wall_area_m2: f64,
    /// Window-to-wall ratio (`WWR = window_area / gross_wall_area`).
    pub wwr: f64,
    /// Opaque wall conduction component in `W/m^2`.
    pub wall_conduction_w_m2: f64,
    /// Fenestration conduction component in `W/m^2`.
    pub fenestration_conduction_w_m2: f64,
    /// Fenestration solar transmission component in `W/m^2`.
    pub solar_w_m2: f64,
    /// Total wall OTTV in `W/m^2`.
    pub total_ottv_w_m2: f64,
    /// Maximum permitted OTTV threshold in `W/m^2`.
    pub max_ottv_w_m2: f64,
    /// `true` when `total_ottv_w_m2 <= max_ottv_w_m2`.
    pub passed_ottv: bool,
    /// Roof RTTV report when the zone envelope has positive gross roof area.
    pub rttv: Option<RttvReport>,
    /// Overall compliance (`passed_ottv` and, if present, `rttv.passed`).
    pub passed: bool,
}

/// Evaluates Roof Thermal Transfer Value (RTTV) for a [`ZoneEnvelope`] against an [`OttvConfig`].
pub fn evaluate_rttv(
    envelope: &ZoneEnvelope,
    config: &OttvConfig,
) -> Result<RttvReport, MeprError> {
    envelope.validate()?;
    config.validate()?;

    let gross_roof_area_m2 = envelope.gross_roof_area_m2()?;
    check_positive(gross_roof_area_m2, "gross_roof_area_m2")?;
    let srr = envelope.skylight_area_m2()? / gross_roof_area_m2;

    let roof_td_eq = config.roof_td_eq.unwrap_or(config.td_eq);
    let roof_dt_fen = config
        .roof_dt_fenestration
        .unwrap_or(config.dt_fenestration);
    let roof_alpha_solar = config.roof_alpha_solar.unwrap_or(config.alpha_solar);

    let mut roof_cond_sum = 0.0;
    for roof in &envelope.roofs {
        let abs_mult = if config.use_wall_solar_absorptance {
            roof.solar_absorptance
        } else {
            1.0
        };
        roof_cond_sum += config.alpha_conduction
            * abs_mult
            * roof.area_m2
            * roof.assembly.u_value()?
            * roof_td_eq;
    }

    let mut sky_cond_sum = 0.0;
    let mut sky_solar_sum = 0.0;
    for sky in envelope
        .glazing
        .iter()
        .filter(|g| g.kind == GlazingKind::Skylight)
    {
        sky_cond_sum += config.alpha_fenestration_conduction
            * sky.area_m2
            * sky.assembly.u_value_w_m2_k
            * roof_dt_fen;
        let sf = match config
            .roof_solar_factor
            .or(config.sf_by_orientation.roof_horizontal)
        {
            Some(v) => v,
            None => config.sf_by_orientation.for_azimuth_deg(sky.azimuth_deg)?,
        };
        sky_solar_sum += roof_alpha_solar
            * sky.area_m2
            * sky.assembly.shading_coefficient
            * sky.external_shading_factor
            * sf;
    }

    let roof_conduction_w_m2 = roof_cond_sum / gross_roof_area_m2;
    let skylight_conduction_w_m2 = sky_cond_sum / gross_roof_area_m2;
    let solar_w_m2 = sky_solar_sum / gross_roof_area_m2;
    let total_rttv_w_m2 = roof_conduction_w_m2 + skylight_conduction_w_m2 + solar_w_m2;
    let passed = total_rttv_w_m2 <= config.max_rttv;

    Ok(RttvReport {
        gross_roof_area_m2,
        srr,
        roof_conduction_w_m2,
        skylight_conduction_w_m2,
        solar_w_m2,
        total_rttv_w_m2,
        max_rttv_w_m2: config.max_rttv,
        passed,
    })
}

/// Evaluates Overall Thermal Transfer Value (OTTV) and optional RTTV for a [`ZoneEnvelope`].
pub fn evaluate_ottv(
    envelope: &ZoneEnvelope,
    config: &OttvConfig,
) -> Result<OttvReport, MeprError> {
    envelope.validate()?;
    config.validate()?;

    let gross_wall_area_m2 = envelope.gross_wall_area_m2()?;
    check_positive(gross_wall_area_m2, "gross_wall_area_m2")?;
    let wwr = envelope.window_area_m2()? / gross_wall_area_m2;

    let mut wall_cond_sum = 0.0;
    for wall in &envelope.walls {
        let abs_mult = if config.use_wall_solar_absorptance {
            wall.solar_absorptance
        } else {
            1.0
        };
        wall_cond_sum += config.alpha_conduction
            * abs_mult
            * wall.area_m2
            * wall.assembly.u_value()?
            * config.td_eq;
    }

    let mut fen_cond_sum = 0.0;
    let mut solar_sum = 0.0;
    for win in envelope
        .glazing
        .iter()
        .filter(|g| g.kind == GlazingKind::Window)
    {
        fen_cond_sum += config.alpha_fenestration_conduction
            * win.area_m2
            * win.assembly.u_value_w_m2_k
            * config.dt_fenestration;
        let sf = config.sf_by_orientation.for_azimuth_deg(win.azimuth_deg)?;
        solar_sum += config.alpha_solar
            * win.area_m2
            * win.assembly.shading_coefficient
            * win.external_shading_factor
            * sf;
    }

    let wall_conduction_w_m2 = wall_cond_sum / gross_wall_area_m2;
    let fenestration_conduction_w_m2 = fen_cond_sum / gross_wall_area_m2;
    let solar_w_m2 = solar_sum / gross_wall_area_m2;
    let total_ottv_w_m2 = wall_conduction_w_m2 + fenestration_conduction_w_m2 + solar_w_m2;
    let passed_ottv = total_ottv_w_m2 <= config.max_ottv;

    let rttv = if envelope.gross_roof_area_m2()? > 0.0 {
        Some(evaluate_rttv(envelope, config)?)
    } else {
        None
    };
    let passed = passed_ottv && rttv.as_ref().is_none_or(|r| r.passed);

    Ok(OttvReport {
        label: config.label.clone(),
        gross_wall_area_m2,
        wwr,
        wall_conduction_w_m2,
        fenestration_conduction_w_m2,
        solar_w_m2,
        total_ottv_w_m2,
        max_ottv_w_m2: config.max_ottv,
        passed_ottv,
        rttv,
        passed,
    })
}

#[cfg(test)]
mod tests {
    use super::{CompassDirection, OttvConfig, evaluate_ottv, evaluate_rttv};
    use crate::envelope::{
        GlazingAssembly, GlazingElement, MaterialLayer, OpaqueAssembly, OpaqueWall, RoofElement,
        SurfaceFilm, ZoneEnvelope,
    };
    use mepr_core::MeprError;

    #[test]
    fn ottv_and_rttv_match_exact_analytical_values() -> Result<(), Box<dyn std::error::Error>> {
        let cfg = OttvConfig::tropical_reference()?;

        // Wall assembly with exact R = 0.50 -> U = 2.0 W/(m^2*K)
        let wall_asm = OpaqueAssembly::new(
            "Wall",
            vec![MaterialLayer::with_r_override(
                "Core", 0.15, 0.50, 1500.0, 900.0,
            )?],
            SurfaceFilm::new(0.0, 0.0)?,
        )?;
        // Roof assembly with exact R = 2.0 -> U = 0.5 W/(m^2*K)
        let roof_asm = OpaqueAssembly::new(
            "Roof",
            vec![MaterialLayer::with_r_override(
                "Insul", 0.20, 2.0, 40.0, 1000.0,
            )?],
            SurfaceFilm::new(0.0, 0.0)?,
        )?;
        // Window with U = 2.5, SC = 0.40 -> SHGC = 0.40 * 0.87
        let win_asm = GlazingAssembly::from_sc("Glazing", 2.5, 0.40, 0.55)?;
        let sky_asm = GlazingAssembly::from_sc("Skylight", 3.0, 0.30, 0.45)?;

        let mut env = ZoneEnvelope::new();
        // 70 m^2 opaque West wall + 30 m^2 West window -> gross wall = 100 m^2, WWR = 0.30
        env.walls.push(OpaqueWall::vertical(
            "West Wall",
            wall_asm,
            70.0,
            270.0,
            0.6,
        )?);
        env.glazing
            .push(GlazingElement::window("West Win", win_asm, 30.0, 270.0)?);
        // 95 m^2 flat roof + 5 m^2 skylight -> gross roof = 100 m^2, SRR = 0.05
        env.roofs
            .push(RoofElement::flat("Main Roof", roof_asm, 95.0, 0.7)?);
        env.glazing
            .push(GlazingElement::skylight("Skylight", sky_asm, 5.0)?);

        let report = evaluate_ottv(&env, &cfg)?;
        // Wall conduction: 1.0 * 70 * 2.0 * 12.0 / 100 = 16.8 W/m^2
        // Fenestration conduction: 1.0 * 30 * 2.5 * 4.0 / 100 = 3.0 W/m^2
        // Solar (West SF = 215.0): 1.0 * 30 * 0.40 * 1.0 * 215.0 / 100 = 25.8 W/m^2
        // Total OTTV = 45.6 W/m^2 <= 50.0 -> passed
        assert!((report.gross_wall_area_m2 - 100.0).abs() < 1.0e-12);
        assert!((report.wwr - 0.30).abs() < 1.0e-12);
        assert!((report.wall_conduction_w_m2 - 16.8).abs() < 1.0e-12);
        assert!((report.fenestration_conduction_w_m2 - 3.0).abs() < 1.0e-12);
        assert!((report.solar_w_m2 - 25.8).abs() < 1.0e-12);
        assert!((report.total_ottv_w_m2 - 45.6).abs() < 1.0e-12);
        assert!(report.passed_ottv);

        let rttv = evaluate_rttv(&env, &cfg)?;
        // Roof conduction: 1.0 * 95 * 0.5 * 25.0 / 100 = 11.875 W/m^2
        // Skylight conduction: 1.0 * 5 * 3.0 * 5.0 / 100 = 0.75 W/m^2
        // Skylight solar (SF = 250.0): 1.0 * 5 * 0.30 * 1.0 * 250.0 / 100 = 3.75 W/m^2
        // Total RTTV = 16.375 W/m^2 <= 25.0 -> passed
        assert!((rttv.srr - 0.05).abs() < 1.0e-12);
        assert!((rttv.roof_conduction_w_m2 - 11.875).abs() < 1.0e-12);
        assert!((rttv.skylight_conduction_w_m2 - 0.75).abs() < 1.0e-12);
        assert!((rttv.solar_w_m2 - 3.75).abs() < 1.0e-12);
        assert!((rttv.total_rttv_w_m2 - 16.375).abs() < 1.0e-12);
        assert!(rttv.passed);
        assert!(report.passed);

        // Verify failure case when max_ottv is tightened below 45.6
        let mut strict = cfg;
        strict.max_ottv = 40.0;
        let failed = evaluate_ottv(&env, &strict)?;
        assert!(!failed.passed_ottv);
        assert!(!failed.passed);
        Ok(())
    }

    #[test]
    fn json_presets_roundtrip_and_compass_mapping() -> Result<(), Box<dyn std::error::Error>> {
        for preset in [
            OttvConfig::tropical_reference()?,
            OttvConfig::temperate_reference()?,
        ] {
            let json = preset.to_json_string()?;
            let decoded = OttvConfig::from_json_str(&json)?;
            assert_eq!(decoded, preset);
        }

        assert_eq!(
            CompassDirection::from_azimuth_deg(0.0)?,
            CompassDirection::North
        );
        assert_eq!(
            CompassDirection::from_azimuth_deg(355.0)?,
            CompassDirection::North
        );
        assert_eq!(
            CompassDirection::from_azimuth_deg(90.0)?,
            CompassDirection::East
        );
        assert_eq!(
            CompassDirection::from_azimuth_deg(180.0)?,
            CompassDirection::South
        );
        assert_eq!(
            CompassDirection::from_azimuth_deg(270.0)?,
            CompassDirection::West
        );

        assert!(matches!(
            OttvConfig::from_json_str("{invalid json"),
            Err(MeprError::Json(_))
        ));

        // Wall-only zone with external shading and surface absorptance weighting
        let wall_asm = OpaqueAssembly::new(
            "Wall",
            vec![MaterialLayer::with_r_override(
                "Core", 0.15, 0.50, 1500.0, 900.0,
            )?],
            SurfaceFilm::new(0.0, 0.0)?,
        )?;
        let win_asm = GlazingAssembly::from_sc("Glazing", 2.5, 0.40, 0.55)?;
        let mut wall_only = ZoneEnvelope::new();
        wall_only
            .walls
            .push(OpaqueWall::vertical("North", wall_asm, 80.0, 0.0, 0.5)?);
        wall_only.glazing.push(GlazingElement::new(
            "Shaded North Win",
            win_asm,
            crate::envelope::GlazingKind::Window,
            20.0,
            0.0,
            90.0,
            0.5,
        )?);
        let mut abs_cfg = OttvConfig::temperate_reference()?;
        abs_cfg.use_wall_solar_absorptance = true;
        let report = evaluate_ottv(&wall_only, &abs_cfg)?;
        assert!(report.rttv.is_none());
        // Wall cond: 1.0 * 0.5 * 80 * 2.0 * 10.0 / 100 = 8.0
        // Fen cond: 1.0 * 20 * 2.5 * 5.0 / 100 = 2.5
        // Solar (North SF = 75.0, shade = 0.5): 1.0 * 20 * 0.40 * 0.5 * 75.0 / 100 = 3.0
        assert!((report.wall_conduction_w_m2 - 8.0).abs() < 1.0e-12);
        assert!((report.fenestration_conduction_w_m2 - 2.5).abs() < 1.0e-12);
        assert!((report.solar_w_m2 - 3.0).abs() < 1.0e-12);
        assert!((report.total_ottv_w_m2 - 13.5).abs() < 1.0e-12);

        abs_cfg.label = Some("   ".to_string());
        assert!(matches!(
            abs_cfg.validate(),
            Err(MeprError::InvalidParameter(_))
        ));
        Ok(())
    }
}
