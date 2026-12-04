//! Multi-layer opaque wall, roof, floor, and fenestration thermal envelope assemblies in SI units.

use mepr_core::MeprError;
use serde::{Deserialize, Serialize};

use crate::validate::{
    check_finite, check_non_empty, check_non_negative, check_positive, check_range,
    check_unit_interval,
};

const SHGC_REFERENCE_CLEAR_GLASS: f64 = 0.87;
const MAX_SHADING_COEFFICIENT: f64 = 1.25;

/// Envelope thermal mass category used to select Conduction Time Series (CTS) defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ThermalMass {
    /// Low thermal mass (curtain wall, steel stud, light metal deck).
    Lightweight,
    /// Medium thermal mass (brick veneer, insulated concrete block).
    Mediumweight,
    /// High thermal mass (heavy masonry, cast concrete).
    Heavyweight,
}

/// Homogeneous or R-value-overridden material layer inside an [`OpaqueAssembly`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaterialLayer {
    /// Material layer name.
    pub name: String,
    /// Layer thickness in meters (`m`).
    pub thickness_m: f64,
    /// Thermal conductivity in `W/(m*K)`.
    pub conductivity_w_m_k: f64,
    /// Bulk mass density in `kg/m^3`.
    pub density_kg_m3: f64,
    /// Specific heat capacity in `J/(kg*K)`.
    pub specific_heat_j_kg_k: f64,
    /// Optional explicit thermal resistance override in `m^2*K/W` (e.g., for air cavities).
    pub r_override_m2_k_w: Option<f64>,
}

impl MaterialLayer {
    /// Creates a conductive solid layer defined by thickness, conductivity, density, and specific heat.
    pub fn new(
        name: impl Into<String>,
        thickness_m: f64,
        conductivity_w_m_k: f64,
        density_kg_m3: f64,
        specific_heat_j_kg_k: f64,
    ) -> Result<Self, MeprError> {
        let layer = Self {
            name: name.into(),
            thickness_m,
            conductivity_w_m_k,
            density_kg_m3,
            specific_heat_j_kg_k,
            r_override_m2_k_w: None,
        };
        layer.validate()?;
        Ok(layer)
    }

    /// Creates a layer whose thermal resistance is specified directly (such as an enclosed air gap).
    pub fn with_r_override(
        name: impl Into<String>,
        thickness_m: f64,
        r_m2_k_w: f64,
        density_kg_m3: f64,
        specific_heat_j_kg_k: f64,
    ) -> Result<Self, MeprError> {
        check_non_negative(thickness_m, "thickness_m")?;
        check_positive(r_m2_k_w, "r_override_m2_k_w")?;
        let conductivity = if thickness_m > 0.0 {
            thickness_m / r_m2_k_w
        } else {
            0.0
        };
        let layer = Self {
            name: name.into(),
            thickness_m,
            conductivity_w_m_k: conductivity,
            density_kg_m3,
            specific_heat_j_kg_k,
            r_override_m2_k_w: Some(r_m2_k_w),
        };
        layer.validate()?;
        Ok(layer)
    }

    /// Checks physical validity of all layer properties.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.name, "name")?;
        check_non_negative(self.density_kg_m3, "density_kg_m3")?;
        check_non_negative(self.specific_heat_j_kg_k, "specific_heat_j_kg_k")?;
        match self.r_override_m2_k_w {
            Some(r) => {
                check_non_negative(self.thickness_m, "thickness_m")?;
                check_non_negative(self.conductivity_w_m_k, "conductivity_w_m_k")?;
                check_positive(r, "r_override_m2_k_w")?;
            }
            None => {
                check_positive(self.thickness_m, "thickness_m")?;
                check_positive(self.conductivity_w_m_k, "conductivity_w_m_k")?;
            }
        }
        Ok(())
    }

    /// Returns layer thermal resistance `R` in `m^2*K/W`.
    pub fn thermal_resistance(&self) -> Result<f64, MeprError> {
        self.validate()?;
        Ok(match self.r_override_m2_k_w {
            Some(r) => r,
            None => self.thickness_m / self.conductivity_w_m_k,
        })
    }

    /// Returns layer areal heat capacity `rho * c_p * d` in `J/(m^2*K)`.
    pub fn areal_heat_capacity(&self) -> Result<f64, MeprError> {
        self.validate()?;
        Ok(self.density_kg_m3 * self.specific_heat_j_kg_k * self.thickness_m)
    }
}

/// Combined convective and radiative interior and exterior surface film resistances (`m^2*K/W`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurfaceFilm {
    /// Interior surface air film resistance in `m^2*K/W`.
    pub r_in_m2_k_w: f64,
    /// Exterior surface air film resistance in `m^2*K/W`.
    pub r_out_m2_k_w: f64,
}

impl SurfaceFilm {
    /// Creates and validates custom interior and exterior surface film resistances (`>= 0`).
    pub fn new(r_in_m2_k_w: f64, r_out_m2_k_w: f64) -> Result<Self, MeprError> {
        let film = Self {
            r_in_m2_k_w,
            r_out_m2_k_w,
        };
        film.validate()?;
        Ok(film)
    }

    /// ASHRAE vertical wall cooling surface films (`R_in = 0.12`, `R_out = 0.044` for 3.4 m/s wind).
    #[must_use]
    pub const fn ashrae_wall_summer() -> Self {
        Self {
            r_in_m2_k_w: 0.12,
            r_out_m2_k_w: 0.044,
        }
    }

    /// ASHRAE vertical wall heating surface films (`R_in = 0.12`, `R_out = 0.030` for 6.7 m/s wind).
    #[must_use]
    pub const fn ashrae_wall_winter() -> Self {
        Self {
            r_in_m2_k_w: 0.12,
            r_out_m2_k_w: 0.030,
        }
    }

    /// ASHRAE horizontal roof cooling surface films (`R_in = 0.16` downward flow, `R_out = 0.044`).
    #[must_use]
    pub const fn ashrae_roof_summer() -> Self {
        Self {
            r_in_m2_k_w: 0.16,
            r_out_m2_k_w: 0.044,
        }
    }

    /// ASHRAE horizontal roof heating surface films (`R_in = 0.11` upward flow, `R_out = 0.030`).
    #[must_use]
    pub const fn ashrae_roof_winter() -> Self {
        Self {
            r_in_m2_k_w: 0.11,
            r_out_m2_k_w: 0.030,
        }
    }

    /// ISO 6946 horizontal heat flow (wall) surface films (`R_in = 0.13`, `R_out = 0.04`).
    #[must_use]
    pub const fn iso_wall() -> Self {
        Self {
            r_in_m2_k_w: 0.13,
            r_out_m2_k_w: 0.04,
        }
    }

    /// ISO 6946 upward heat flow (roof) surface films (`R_in = 0.10`, `R_out = 0.04`).
    #[must_use]
    pub const fn iso_roof() -> Self {
        Self {
            r_in_m2_k_w: 0.10,
            r_out_m2_k_w: 0.04,
        }
    }

    /// Checks that both surface film resistances are finite and non-negative.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_negative(self.r_in_m2_k_w, "r_in_m2_k_w")?;
        check_non_negative(self.r_out_m2_k_w, "r_out_m2_k_w")?;
        Ok(())
    }

    /// Returns combined interior and exterior surface film resistance (`m^2*K/W`).
    pub fn total_resistance(&self) -> Result<f64, MeprError> {
        self.validate()?;
        Ok(self.r_in_m2_k_w + self.r_out_m2_k_w)
    }

    /// Returns exterior surface heat transfer coefficient `h_out = 1 / r_out` in `W/(m^2*K)`.
    pub fn h_out_w_m2_k(&self) -> Result<f64, MeprError> {
        self.validate()?;
        check_positive(self.r_out_m2_k_w, "r_out_m2_k_w")?;
        Ok(1.0 / self.r_out_m2_k_w)
    }

    /// Returns interior surface heat transfer coefficient `h_in = 1 / r_in` in `W/(m^2*K)`.
    pub fn h_in_w_m2_k(&self) -> Result<f64, MeprError> {
        self.validate()?;
        check_positive(self.r_in_m2_k_w, "r_in_m2_k_w")?;
        Ok(1.0 / self.r_in_m2_k_w)
    }
}

/// Multi-layer opaque envelope construction ordered from exterior to interior.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpaqueAssembly {
    /// Assembly name or identifier.
    pub name: String,
    /// Ordered material layers from exterior to interior.
    pub layers: Vec<MaterialLayer>,
    /// Interior and exterior surface air film resistances.
    pub surface_film: SurfaceFilm,
}

impl OpaqueAssembly {
    /// Creates and validates an [`OpaqueAssembly`].
    pub fn new(
        name: impl Into<String>,
        layers: Vec<MaterialLayer>,
        surface_film: SurfaceFilm,
    ) -> Result<Self, MeprError> {
        let assembly = Self {
            name: name.into(),
            layers,
            surface_film,
        };
        assembly.validate()?;
        Ok(assembly)
    }

    /// Validates assembly name, non-empty layer list, surface films, and positive total resistance.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.name, "name")?;
        if self.layers.is_empty() {
            return Err(MeprError::InvalidParameter(
                "layers must contain at least one MaterialLayer".to_string(),
            ));
        }
        self.surface_film.validate()?;
        let mut r_sum = self.surface_film.total_resistance()?;
        for layer in &self.layers {
            r_sum += layer.thermal_resistance()?;
        }
        check_positive(r_sum, "total_resistance")?;
        Ok(())
    }

    /// Returns sum of material layer thermal resistances without surface films (`m^2*K/W`).
    pub fn r_layers(&self) -> Result<f64, MeprError> {
        self.validate()?;
        let mut r = 0.0;
        for layer in &self.layers {
            r += layer.thermal_resistance()?;
        }
        Ok(r)
    }

    /// Returns total assembly thermal resistance `R_total` including surface films (`m^2*K/W`).
    pub fn r_value(&self) -> Result<f64, MeprError> {
        Ok(self.r_layers()? + self.surface_film.total_resistance()?)
    }

    /// Returns overall thermal transmittance `U = 1 / R_total` in `W/(m^2*K)`.
    pub fn u_value(&self) -> Result<f64, MeprError> {
        Ok(1.0 / self.r_value()?)
    }

    /// Returns total areal heat capacity `sum(rho_i * c_p_i * d_i)` in `J/(m^2*K)`.
    pub fn areal_heat_capacity(&self) -> Result<f64, MeprError> {
        self.validate()?;
        let mut cap = 0.0;
        for layer in &self.layers {
            cap += layer.areal_heat_capacity()?;
        }
        Ok(cap)
    }
}

/// Fenestration glazing and frame optical/thermal performance specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlazingAssembly {
    /// Glazing assembly name or identifier.
    pub name: String,
    /// Whole-window U-value in `W/(m^2*K)` (`> 0`).
    pub u_value_w_m2_k: f64,
    /// Solar Heat Gain Coefficient (SHGC) in `0.0..=1.0`.
    pub shgc: f64,
    /// Shading Coefficient (`SC = SHGC / 0.87`) in `0.0..=1.25`.
    pub shading_coefficient: f64,
    /// Visible light transmittance (`VLT`) in `0.0..=1.0`.
    pub visible_transmittance: f64,
}

impl GlazingAssembly {
    /// Creates and validates a [`GlazingAssembly`] with explicit SHGC and shading coefficient.
    pub fn new(
        name: impl Into<String>,
        u_value_w_m2_k: f64,
        shgc: f64,
        shading_coefficient: f64,
        visible_transmittance: f64,
    ) -> Result<Self, MeprError> {
        let glazing = Self {
            name: name.into(),
            u_value_w_m2_k,
            shgc,
            shading_coefficient,
            visible_transmittance,
        };
        glazing.validate()?;
        Ok(glazing)
    }

    /// Creates a [`GlazingAssembly`] from SHGC and derives `shading_coefficient = shgc / 0.87`.
    pub fn from_shgc(
        name: impl Into<String>,
        u_value_w_m2_k: f64,
        shgc: f64,
        visible_transmittance: f64,
    ) -> Result<Self, MeprError> {
        check_unit_interval(shgc, "shgc")?;
        Self::new(
            name,
            u_value_w_m2_k,
            shgc,
            shgc / SHGC_REFERENCE_CLEAR_GLASS,
            visible_transmittance,
        )
    }

    /// Creates a [`GlazingAssembly`] from shading coefficient and derives `shgc = sc * 0.87`.
    pub fn from_sc(
        name: impl Into<String>,
        u_value_w_m2_k: f64,
        shading_coefficient: f64,
        visible_transmittance: f64,
    ) -> Result<Self, MeprError> {
        check_range(
            shading_coefficient,
            0.0,
            1.0 / SHGC_REFERENCE_CLEAR_GLASS,
            "shading_coefficient",
        )?;
        let shgc = (shading_coefficient * SHGC_REFERENCE_CLEAR_GLASS).min(1.0);
        Self::new(
            name,
            u_value_w_m2_k,
            shgc,
            shading_coefficient,
            visible_transmittance,
        )
    }

    /// Validates all glazing optical and thermal parameters.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.name, "name")?;
        check_positive(self.u_value_w_m2_k, "u_value_w_m2_k")?;
        check_unit_interval(self.shgc, "shgc")?;
        check_range(
            self.shading_coefficient,
            0.0,
            MAX_SHADING_COEFFICIENT,
            "shading_coefficient",
        )?;
        check_unit_interval(self.visible_transmittance, "visible_transmittance")?;
        Ok(())
    }
}

/// Exterior opaque wall element with orientation, tilt, net area, and solar absorptance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpaqueWall {
    /// Wall element label.
    pub name: String,
    /// Multi-layer opaque construction.
    pub assembly: OpaqueAssembly,
    /// Net opaque wall area in `m^2` (excluding window openings).
    pub area_m2: f64,
    /// Outward surface compass azimuth in degrees (`0` = North, `90` = East, `180` = South, `270` = West).
    pub azimuth_deg: f64,
    /// Tilt from horizontal in degrees (`90.0` for a vertical wall, within `0.0..=180.0`).
    pub tilt_deg: f64,
    /// Exterior solar absorptance in `0.0..=1.0`.
    pub solar_absorptance: f64,
    /// Optional thermal mass override for Conduction Time Series selection.
    pub thermal_mass: Option<ThermalMass>,
}

impl OpaqueWall {
    /// Creates an exterior opaque wall with explicit tilt (`0.0..=180.0` deg).
    pub fn new(
        name: impl Into<String>,
        assembly: OpaqueAssembly,
        area_m2: f64,
        azimuth_deg: f64,
        tilt_deg: f64,
        solar_absorptance: f64,
    ) -> Result<Self, MeprError> {
        let wall = Self {
            name: name.into(),
            assembly,
            area_m2,
            azimuth_deg,
            tilt_deg,
            solar_absorptance,
            thermal_mass: None,
        };
        wall.validate()?;
        Ok(wall)
    }

    /// Creates a vertical (`tilt_deg = 90.0`) exterior opaque wall.
    pub fn vertical(
        name: impl Into<String>,
        assembly: OpaqueAssembly,
        area_m2: f64,
        azimuth_deg: f64,
        solar_absorptance: f64,
    ) -> Result<Self, MeprError> {
        Self::new(
            name,
            assembly,
            area_m2,
            azimuth_deg,
            90.0,
            solar_absorptance,
        )
    }

    /// Validates wall geometry, assembly, orientation, and solar absorptance.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.name, "name")?;
        self.assembly.validate()?;
        check_positive(self.area_m2, "area_m2")?;
        check_range(self.azimuth_deg, 0.0, 360.0, "azimuth_deg")?;
        check_range(self.tilt_deg, 0.0, 180.0, "tilt_deg")?;
        check_unit_interval(self.solar_absorptance, "solar_absorptance")?;
        Ok(())
    }
}

/// Exterior opaque roof element with orientation, tilt, net area, and solar absorptance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoofElement {
    /// Roof element label.
    pub name: String,
    /// Multi-layer opaque roof construction.
    pub assembly: OpaqueAssembly,
    /// Net opaque roof area in `m^2` (excluding skylight openings).
    pub area_m2: f64,
    /// Outward surface compass azimuth in degrees (`0.0..=360.0`; ignored when `tilt_deg == 0.0`).
    pub azimuth_deg: f64,
    /// Tilt from horizontal in degrees (`0.0` for flat roof, within `0.0..=90.0`).
    pub tilt_deg: f64,
    /// Exterior solar absorptance in `0.0..=1.0`.
    pub solar_absorptance: f64,
    /// Optional thermal mass override for Conduction Time Series selection.
    pub thermal_mass: Option<ThermalMass>,
}

impl RoofElement {
    /// Creates an opaque roof element with explicit tilt and azimuth.
    pub fn new(
        name: impl Into<String>,
        assembly: OpaqueAssembly,
        area_m2: f64,
        azimuth_deg: f64,
        tilt_deg: f64,
        solar_absorptance: f64,
    ) -> Result<Self, MeprError> {
        let roof = Self {
            name: name.into(),
            assembly,
            area_m2,
            azimuth_deg,
            tilt_deg,
            solar_absorptance,
            thermal_mass: None,
        };
        roof.validate()?;
        Ok(roof)
    }

    /// Creates a flat horizontal (`tilt_deg = 0.0`) opaque roof element.
    pub fn flat(
        name: impl Into<String>,
        assembly: OpaqueAssembly,
        area_m2: f64,
        solar_absorptance: f64,
    ) -> Result<Self, MeprError> {
        Self::new(name, assembly, area_m2, 0.0, 0.0, solar_absorptance)
    }

    /// Validates roof geometry, assembly, tilt, and solar absorptance.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.name, "name")?;
        self.assembly.validate()?;
        check_positive(self.area_m2, "area_m2")?;
        check_range(self.azimuth_deg, 0.0, 360.0, "azimuth_deg")?;
        check_range(self.tilt_deg, 0.0, 90.0, "tilt_deg")?;
        check_unit_interval(self.solar_absorptance, "solar_absorptance")?;
        Ok(())
    }
}

/// Fenestration classification separating wall glazing (OTTV) from roof glazing (RTTV).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum GlazingKind {
    /// Vertical or sloped wall window contributing to wall gross area and OTTV.
    Window,
    /// Horizontal or sloped roof skylight contributing to roof gross area and RTTV.
    Skylight,
}

/// Glazed window or skylight element with area, orientation, tilt, and shading multiplier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GlazingElement {
    /// Glazing element label.
    pub name: String,
    /// Fenestration optical and thermal properties.
    pub assembly: GlazingAssembly,
    /// Window (wall) or skylight (roof) classification.
    pub kind: GlazingKind,
    /// Glazed rough opening area in `m^2`.
    pub area_m2: f64,
    /// Outward normal compass azimuth in degrees (`0.0..=360.0`).
    pub azimuth_deg: f64,
    /// Tilt from horizontal in degrees (`90.0` for vertical windows, `0.0` for flat skylights).
    pub tilt_deg: f64,
    /// External shading multiplier on incident solar gain in `0.0..=1.0` (`1.0` = unshaded).
    pub external_shading_factor: f64,
}

impl GlazingElement {
    /// Creates a glazing element with explicit orientation, tilt, kind, and shading factor.
    pub fn new(
        name: impl Into<String>,
        assembly: GlazingAssembly,
        kind: GlazingKind,
        area_m2: f64,
        azimuth_deg: f64,
        tilt_deg: f64,
        external_shading_factor: f64,
    ) -> Result<Self, MeprError> {
        let elem = Self {
            name: name.into(),
            assembly,
            kind,
            area_m2,
            azimuth_deg,
            tilt_deg,
            external_shading_factor,
        };
        elem.validate()?;
        Ok(elem)
    }

    /// Creates an unshaded vertical (`tilt_deg = 90.0`) wall window.
    pub fn window(
        name: impl Into<String>,
        assembly: GlazingAssembly,
        area_m2: f64,
        azimuth_deg: f64,
    ) -> Result<Self, MeprError> {
        Self::new(
            name,
            assembly,
            GlazingKind::Window,
            area_m2,
            azimuth_deg,
            90.0,
            1.0,
        )
    }

    /// Creates an unshaded horizontal (`tilt_deg = 0.0`) roof skylight.
    pub fn skylight(
        name: impl Into<String>,
        assembly: GlazingAssembly,
        area_m2: f64,
    ) -> Result<Self, MeprError> {
        Self::new(
            name,
            assembly,
            GlazingKind::Skylight,
            area_m2,
            0.0,
            0.0,
            1.0,
        )
    }

    /// Validates glazing geometry, assembly, and shading factor.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.name, "name")?;
        self.assembly.validate()?;
        check_positive(self.area_m2, "area_m2")?;
        check_range(self.azimuth_deg, 0.0, 360.0, "azimuth_deg")?;
        check_range(self.tilt_deg, 0.0, 180.0, "tilt_deg")?;
        check_unit_interval(self.external_shading_factor, "external_shading_factor")?;
        Ok(())
    }
}

/// Thermal boundary condition for a floor or ground slab element.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FloorExposure {
    /// Suspended floor exposed to outdoor ambient air temperature.
    Ambient,
    /// Floor over an unconditioned space or deep ground at a constant boundary temperature (`°C`).
    BoundaryTemp {
        /// Adjacent space or ground boundary temperature in degrees Celsius (`°C`).
        temp_c: f64,
    },
    /// Slab-on-grade perimeter conduction using an ASHRAE F-factor (`W/(m*K)`).
    SlabOnGrade {
        /// Exposed slab edge perimeter in meters (`m`).
        perimeter_m: f64,
        /// ASHRAE F-factor heat loss per unit perimeter and temperature difference (`W/(m*K)`).
        f_factor_w_m_k: f64,
        /// Fixed ground temperature override (`°C`); when `None`, outdoor dry-bulb temperature is used.
        ground_temp_c: Option<f64>,
    },
}

/// Floor or slab-on-grade thermal element in a [`ZoneEnvelope`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FloorElement {
    /// Floor element label.
    pub name: String,
    /// Opaque floor construction (required for `Ambient` and `BoundaryTemp` exposures).
    pub assembly: Option<OpaqueAssembly>,
    /// Floor area in `m^2`.
    pub area_m2: f64,
    /// Thermal boundary condition.
    pub exposure: FloorExposure,
}

impl FloorElement {
    /// Creates an exposed floor over ambient outdoor air.
    pub fn exposed(
        name: impl Into<String>,
        assembly: OpaqueAssembly,
        area_m2: f64,
    ) -> Result<Self, MeprError> {
        let floor = Self {
            name: name.into(),
            assembly: Some(assembly),
            area_m2,
            exposure: FloorExposure::Ambient,
        };
        floor.validate()?;
        Ok(floor)
    }

    /// Creates a floor over an adjacent or ground zone at constant `boundary_temp_c` (`°C`).
    pub fn over_boundary(
        name: impl Into<String>,
        assembly: OpaqueAssembly,
        area_m2: f64,
        boundary_temp_c: f64,
    ) -> Result<Self, MeprError> {
        let floor = Self {
            name: name.into(),
            assembly: Some(assembly),
            area_m2,
            exposure: FloorExposure::BoundaryTemp {
                temp_c: boundary_temp_c,
            },
        };
        floor.validate()?;
        Ok(floor)
    }

    /// Creates a slab-on-grade floor using perimeter F-factor conduction.
    pub fn slab_on_grade(
        name: impl Into<String>,
        area_m2: f64,
        perimeter_m: f64,
        f_factor_w_m_k: f64,
        ground_temp_c: Option<f64>,
    ) -> Result<Self, MeprError> {
        let floor = Self {
            name: name.into(),
            assembly: None,
            area_m2,
            exposure: FloorExposure::SlabOnGrade {
                perimeter_m,
                f_factor_w_m_k,
                ground_temp_c,
            },
        };
        floor.validate()?;
        Ok(floor)
    }

    /// Validates floor geometry, assembly, and boundary parameters.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.name, "name")?;
        check_positive(self.area_m2, "area_m2")?;
        match self.exposure {
            FloorExposure::Ambient => {
                let assembly = self.assembly.as_ref().ok_or_else(|| {
                    MeprError::InvalidParameter(
                        "FloorExposure::Ambient requires an OpaqueAssembly".to_string(),
                    )
                })?;
                assembly.validate()?;
            }
            FloorExposure::BoundaryTemp { temp_c } => {
                check_finite(temp_c, "temp_c")?;
                let assembly = self.assembly.as_ref().ok_or_else(|| {
                    MeprError::InvalidParameter(
                        "FloorExposure::BoundaryTemp requires an OpaqueAssembly".to_string(),
                    )
                })?;
                assembly.validate()?;
            }
            FloorExposure::SlabOnGrade {
                perimeter_m,
                f_factor_w_m_k,
                ground_temp_c,
            } => {
                check_positive(perimeter_m, "perimeter_m")?;
                check_positive(f_factor_w_m_k, "f_factor_w_m_k")?;
                if let Some(t) = ground_temp_c {
                    check_finite(t, "ground_temp_c")?;
                }
                if let Some(assembly) = &self.assembly {
                    assembly.validate()?;
                }
            }
        }
        Ok(())
    }

    /// Returns effective heat-loss conductance `UA` in `W/K` for this floor element.
    pub fn ua_w_per_k(&self) -> Result<f64, MeprError> {
        self.validate()?;
        match self.exposure {
            FloorExposure::Ambient | FloorExposure::BoundaryTemp { .. } => {
                let assembly = self.assembly.as_ref().ok_or_else(|| {
                    MeprError::InvalidParameter("floor assembly missing".to_string())
                })?;
                Ok(assembly.u_value()? * self.area_m2)
            }
            FloorExposure::SlabOnGrade {
                perimeter_m,
                f_factor_w_m_k,
                ..
            } => Ok(f_factor_w_m_k * perimeter_m),
        }
    }
}

/// Complete building zone thermal envelope consisting of opaque walls, roofs, glazing, and floors.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ZoneEnvelope {
    /// Net opaque exterior walls.
    pub walls: Vec<OpaqueWall>,
    /// Net opaque roofs.
    pub roofs: Vec<RoofElement>,
    /// Wall windows and roof skylights.
    pub glazing: Vec<GlazingElement>,
    /// Exposed or slab-on-grade floor elements.
    pub floors: Vec<FloorElement>,
}

impl ZoneEnvelope {
    /// Creates an empty [`ZoneEnvelope`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates every wall, roof, glazing, and floor element in the envelope.
    pub fn validate(&self) -> Result<(), MeprError> {
        for wall in &self.walls {
            wall.validate()?;
        }
        for roof in &self.roofs {
            roof.validate()?;
        }
        for glass in &self.glazing {
            glass.validate()?;
        }
        for floor in &self.floors {
            floor.validate()?;
        }
        Ok(())
    }

    /// Returns total net opaque wall area in `m^2`.
    pub fn net_opaque_wall_area_m2(&self) -> Result<f64, MeprError> {
        self.validate()?;
        Ok(self.walls.iter().map(|w| w.area_m2).sum())
    }

    /// Returns total wall fenestration area (`GlazingKind::Window`) in `m^2`.
    pub fn window_area_m2(&self) -> Result<f64, MeprError> {
        self.validate()?;
        Ok(self
            .glazing
            .iter()
            .filter(|g| g.kind == GlazingKind::Window)
            .map(|g| g.area_m2)
            .sum())
    }

    /// Returns gross wall area (`net_opaque_wall_area_m2 + window_area_m2`) in `m^2`.
    pub fn gross_wall_area_m2(&self) -> Result<f64, MeprError> {
        Ok(self.net_opaque_wall_area_m2()? + self.window_area_m2()?)
    }

    /// Returns window-to-wall ratio (`window_area / gross_wall_area`) in `0.0..=1.0`.
    pub fn window_to_wall_ratio(&self) -> Result<f64, MeprError> {
        let gross = self.gross_wall_area_m2()?;
        check_positive(gross, "gross_wall_area_m2")?;
        Ok(self.window_area_m2()? / gross)
    }

    /// Returns total net opaque roof area in `m^2`.
    pub fn net_opaque_roof_area_m2(&self) -> Result<f64, MeprError> {
        self.validate()?;
        Ok(self.roofs.iter().map(|r| r.area_m2).sum())
    }

    /// Returns total roof skylight area (`GlazingKind::Skylight`) in `m^2`.
    pub fn skylight_area_m2(&self) -> Result<f64, MeprError> {
        self.validate()?;
        Ok(self
            .glazing
            .iter()
            .filter(|g| g.kind == GlazingKind::Skylight)
            .map(|g| g.area_m2)
            .sum())
    }

    /// Returns gross roof area (`net_opaque_roof_area_m2 + skylight_area_m2`) in `m^2`.
    pub fn gross_roof_area_m2(&self) -> Result<f64, MeprError> {
        Ok(self.net_opaque_roof_area_m2()? + self.skylight_area_m2()?)
    }

    /// Returns skylight-to-roof ratio (`skylight_area / gross_roof_area`) in `0.0..=1.0`.
    pub fn skylight_to_roof_ratio(&self) -> Result<f64, MeprError> {
        let gross = self.gross_roof_area_m2()?;
        check_positive(gross, "gross_roof_area_m2")?;
        Ok(self.skylight_area_m2()? / gross)
    }

    /// Returns aggregate envelope transmission conductance `sum(U * A)` in `W/K`
    /// across all walls, roofs, glazing, and ambient/slab-on-grade floors.
    pub fn total_ua_w_per_k(&self) -> Result<f64, MeprError> {
        self.validate()?;
        let mut ua = 0.0;
        for wall in &self.walls {
            ua += wall.assembly.u_value()? * wall.area_m2;
        }
        for roof in &self.roofs {
            ua += roof.assembly.u_value()? * roof.area_m2;
        }
        for glass in &self.glazing {
            ua += glass.assembly.u_value_w_m2_k * glass.area_m2;
        }
        for floor in &self.floors {
            ua += floor.ua_w_per_k()?;
        }
        Ok(ua)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FloorElement, GlazingAssembly, GlazingElement, MaterialLayer, OpaqueAssembly, OpaqueWall,
        RoofElement, SurfaceFilm, ZoneEnvelope,
    };
    use mepr_core::MeprError;

    #[test]
    fn composite_wall_u_value_and_heat_capacity_match_hand_calculation()
    -> Result<(), Box<dyn std::error::Error>> {
        // Composite wall:
        // Exterior film: 0.044 m^2*K/W
        // 100 mm brick: 0.10 / 0.80 = 0.125 m^2*K/W, C = 1920 * 790 * 0.10 = 151_680 J/(m^2*K)
        // 50 mm air gap: R override = 0.180 m^2*K/W, C = 1.2 * 1005 * 0.05 = 60.3 J/(m^2*K)
        // 75 mm mineral wool: 0.075 / 0.038 = 1.9736842105 m^2*K/W, C = 40 * 840 * 0.075 = 2_520
        // 13 mm gypsum board: 0.013 / 0.16 = 0.08125 m^2*K/W, C = 800 * 1090 * 0.013 = 11_336
        // Interior film: 0.12 m^2*K/W
        let layers = vec![
            MaterialLayer::new("Brick", 0.10, 0.80, 1920.0, 790.0)?,
            MaterialLayer::with_r_override("Air cavity", 0.05, 0.180, 1.2, 1005.0)?,
            MaterialLayer::new("Mineral wool", 0.075, 0.038, 40.0, 840.0)?,
            MaterialLayer::new("Gypsum board", 0.013, 0.16, 800.0, 1090.0)?,
        ];
        let wall_asm = OpaqueAssembly::new(
            "Insulated Brick Cavity Wall",
            layers,
            SurfaceFilm::ashrae_wall_summer(),
        )?;

        let expected_r_layers = 0.125 + 0.180 + (0.075 / 0.038) + 0.08125;
        let expected_r_total = 0.044 + expected_r_layers + 0.12;
        let expected_u = 1.0 / expected_r_total;
        let expected_cap = 151_680.0 + 60.3 + 2_520.0 + 11_336.0;

        assert!((wall_asm.r_layers()? - expected_r_layers).abs() < 1.0e-12);
        assert!((wall_asm.r_value()? - expected_r_total).abs() < 1.0e-12);
        assert!((wall_asm.u_value()? - expected_u).abs() < 1.0e-12);
        assert!((wall_asm.areal_heat_capacity()? - expected_cap).abs() < 1.0e-9);
        Ok(())
    }

    #[test]
    fn zone_envelope_ratios_and_validation() -> Result<(), Box<dyn std::error::Error>> {
        let wall_asm = OpaqueAssembly::new(
            "Wall",
            vec![MaterialLayer::new("Concrete", 0.20, 1.4, 2200.0, 880.0)?],
            SurfaceFilm::ashrae_wall_summer(),
        )?;
        let roof_asm = OpaqueAssembly::new(
            "Roof",
            vec![MaterialLayer::new("Roof", 0.15, 0.04, 35.0, 1000.0)?],
            SurfaceFilm::ashrae_roof_summer(),
        )?;
        let glass_asm = GlazingAssembly::from_shgc("Double Low-E", 1.8, 0.35, 0.62)?;
        assert!((glass_asm.shading_coefficient - 0.35 / 0.87).abs() < 1.0e-12);

        let mut env = ZoneEnvelope::new();
        env.walls.push(OpaqueWall::vertical(
            "South",
            wall_asm.clone(),
            70.0,
            180.0,
            0.6,
        )?);
        env.glazing.push(GlazingElement::window(
            "South Win",
            glass_asm.clone(),
            30.0,
            180.0,
        )?);
        env.roofs.push(RoofElement::flat(
            "Main Roof",
            roof_asm.clone(),
            180.0,
            0.7,
        )?);
        env.glazing
            .push(GlazingElement::skylight("Atrium Sky", glass_asm, 20.0)?);
        env.floors
            .push(FloorElement::slab_on_grade("Slab", 200.0, 60.0, 0.9, None)?);

        assert!((env.gross_wall_area_m2()? - 100.0).abs() < 1.0e-12);
        assert!((env.window_to_wall_ratio()? - 0.30).abs() < 1.0e-12);
        assert!((env.gross_roof_area_m2()? - 200.0).abs() < 1.0e-12);
        assert!((env.skylight_to_roof_ratio()? - 0.10).abs() < 1.0e-12);
        assert!(env.total_ua_w_per_k()? > 0.0);

        let empty_layers = OpaqueAssembly::new("Empty", vec![], SurfaceFilm::iso_wall());
        assert!(matches!(empty_layers, Err(MeprError::InvalidParameter(_))));

        let bad_glazing = GlazingAssembly::from_shgc("Bad", 1.8, 1.1, 0.5);
        assert!(matches!(bad_glazing, Err(MeprError::OutOfRange(_))));

        let exposed_floor = FloorElement::exposed("Over Parking", wall_asm.clone(), 50.0)?;
        assert!((exposed_floor.ua_w_per_k()? - wall_asm.u_value()? * 50.0).abs() < 1.0e-12);
        let boundary_floor = FloorElement::over_boundary("Over Basement", wall_asm, 50.0, 15.0)?;
        assert!(boundary_floor.ua_w_per_k()? > 0.0);
        assert!(matches!(
            MaterialLayer::new("Bad", -0.1, 0.8, 1000.0, 800.0),
            Err(MeprError::InvalidParameter(_))
        ));
        Ok(())
    }
}
