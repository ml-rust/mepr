//! ASHRAE Radiant Time Series (RTS) 24-hour cooling load and steady-state heating load solver.

use mepr_core::{
    ClimateDesignPack, MeprError, MoistAirState, STANDARD_ATMOSPHERIC_PA, enthalpy_kj_per_kg,
    humidity_ratio_from_rh, saturation_vapor_pressure_pa, specific_volume_m3_per_kg,
};
use serde::{Deserialize, Serialize};

use crate::envelope::{FloorExposure, ThermalMass, ZoneEnvelope};
use crate::solar::{ClearSkyModel, SurfaceOrientation, hourly_clear_sky_irradiance};
use crate::validate::{
    check_finite, check_non_empty, check_non_negative, check_positive, check_range,
    check_unit_interval,
};

const HOURS_PER_DAY: usize = 24;
const HUMIDITY_RATIO_COEFF: f64 = 0.621_945;
const SERIES_SUM_TOL: f64 = 1.0e-4;
const ELEVATION_COEFF: f64 = 2.255_77e-5;
const ELEVATION_EXP: f64 = 5.2559;

/// ASHRAE Table 6 outdoor dry-bulb daily range fractions for hours `0..=23` (peak at hour 15).
const ASHRAE_DAILY_RANGE_FRACTIONS: [f64; HOURS_PER_DAY] = [
    0.82, 0.87, 0.92, 0.96, 0.99, 1.00, 0.98, 0.93, 0.84, 0.71, 0.56, 0.39, 0.23, 0.11, 0.03, 0.00,
    0.03, 0.10, 0.21, 0.34, 0.47, 0.58, 0.68, 0.76,
];

/// Standard lightweight wall/roof CTS factors (ASHRAE Wall Group 1; sum = `1.0`).
const CTS_LIGHTWEIGHT: [f64; HOURS_PER_DAY] = [
    0.45, 0.42, 0.10, 0.02, 0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Standard mediumweight wall/roof CTS factors (brick veneer / insulated block; sum = `1.0`).
const CTS_MEDIUMWEIGHT: [f64; HOURS_PER_DAY] = [
    0.03, 0.08, 0.13, 0.14, 0.13, 0.11, 0.09, 0.07, 0.06, 0.04, 0.03, 0.03, 0.02, 0.02, 0.01, 0.01,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Standard heavyweight wall/roof CTS factors (heavy insulated masonry/concrete; sum = `1.0`).
const CTS_HEAVYWEIGHT: [f64; HOURS_PER_DAY] = [
    0.02, 0.02, 0.03, 0.04, 0.05, 0.06, 0.06, 0.06, 0.06, 0.06, 0.06, 0.05, 0.05, 0.05, 0.05, 0.04,
    0.04, 0.04, 0.03, 0.03, 0.03, 0.03, 0.02, 0.02,
];

/// Lightweight zone non-solar Radiant Time Factors (ASHRAE Ch. 18; sum = `1.0`).
const RTF_NON_SOLAR_LIGHT: [f64; HOURS_PER_DAY] = [
    0.47, 0.19, 0.10, 0.06, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Mediumweight zone non-solar Radiant Time Factors (ASHRAE Ch. 18; sum = `1.0`).
const RTF_NON_SOLAR_MEDIUM: [f64; HOURS_PER_DAY] = [
    0.37, 0.16, 0.10, 0.07, 0.05, 0.04, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01,
    0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Heavyweight zone non-solar Radiant Time Factors (ASHRAE Ch. 18; sum = `1.0`).
const RTF_NON_SOLAR_HEAVY: [f64; HOURS_PER_DAY] = [
    0.25, 0.12, 0.09, 0.07, 0.06, 0.05, 0.05, 0.04, 0.04, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02,
    0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.0, 0.0,
];

/// Lightweight zone solar Radiant Time Factors (ASHRAE Ch. 18; sum = `1.0`).
const RTF_SOLAR_LIGHT: [f64; HOURS_PER_DAY] = [
    0.53, 0.19, 0.09, 0.05, 0.03, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.0, 0.0,
    0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Mediumweight zone solar Radiant Time Factors (ASHRAE Ch. 18; sum = `1.0`).
const RTF_SOLAR_MEDIUM: [f64; HOURS_PER_DAY] = [
    0.42, 0.16, 0.09, 0.06, 0.04, 0.04, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01, 0.01, 0.01,
    0.01, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
];

/// Heavyweight zone solar Radiant Time Factors (ASHRAE Ch. 18; sum = `1.0`).
const RTF_SOLAR_HEAVY: [f64; HOURS_PER_DAY] = [
    0.28, 0.13, 0.09, 0.07, 0.05, 0.05, 0.04, 0.04, 0.03, 0.03, 0.03, 0.02, 0.02, 0.02, 0.02, 0.02,
    0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.0, 0.0,
];

fn validate_unit_series(series: &[f64; HOURS_PER_DAY], name: &str) -> Result<(), MeprError> {
    let mut sum = 0.0;
    for (idx, &val) in series.iter().enumerate() {
        check_non_negative(val, &format!("{name}[{idx}]"))?;
        sum += val;
    }
    if (sum - 1.0).abs() > SERIES_SUM_TOL {
        return Err(MeprError::InvalidParameter(format!(
            "{name} factors must sum to 1.0 (±{SERIES_SUM_TOL}), got {sum}"
        )));
    }
    Ok(())
}

fn validate_schedule(schedule: &[f64; HOURS_PER_DAY], name: &str) -> Result<(), MeprError> {
    for (idx, &val) in schedule.iter().enumerate() {
        check_unit_interval(val, &format!("{name}[{idx}]"))?;
    }
    Ok(())
}

/// 24-hour Conduction Time Series (CTS) weighting coefficients (`sum == 1.0`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub enum ConductionTimeSeries {
    /// Low-mass construction (curtain wall, steel stud, light deck).
    Lightweight,
    /// Medium-mass construction (brick veneer, insulated CMU).
    #[default]
    Mediumweight,
    /// High-mass construction (thick insulated concrete or masonry).
    Heavyweight,
    /// User-supplied 24-hour CTS factors summing to `1.0`.
    Custom([f64; HOURS_PER_DAY]),
}

impl ConductionTimeSeries {
    /// Maps an envelope [`ThermalMass`] hint to the matching standard CTS preset.
    #[must_use]
    pub const fn from_mass(mass: ThermalMass) -> Self {
        match mass {
            ThermalMass::Lightweight => Self::Lightweight,
            ThermalMass::Mediumweight => Self::Mediumweight,
            ThermalMass::Heavyweight => Self::Heavyweight,
        }
    }

    /// Validates and returns the 24-hour CTS factor array.
    pub fn factors(&self) -> Result<[f64; HOURS_PER_DAY], MeprError> {
        let arr = match *self {
            Self::Lightweight => CTS_LIGHTWEIGHT,
            Self::Mediumweight => CTS_MEDIUMWEIGHT,
            Self::Heavyweight => CTS_HEAVYWEIGHT,
            Self::Custom(custom) => custom,
        };
        validate_unit_series(&arr, "cts")?;
        Ok(arr)
    }
}

/// 24-hour Radiant Time Factors (RTF) weighting coefficients (`sum == 1.0`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RadiantTimeFactors {
    /// Lightweight zone non-solar RTF preset.
    NonSolarLightweight,
    /// Mediumweight zone non-solar RTF preset.
    NonSolarMediumweight,
    /// Heavyweight zone non-solar RTF preset.
    NonSolarHeavyweight,
    /// Lightweight zone solar RTF preset.
    SolarLightweight,
    /// Mediumweight zone solar RTF preset.
    SolarMediumweight,
    /// Heavyweight zone solar RTF preset.
    SolarHeavyweight,
    /// User-supplied 24-hour RTF factors summing to `1.0`.
    Custom([f64; HOURS_PER_DAY]),
}

impl RadiantTimeFactors {
    /// Validates and returns the 24-hour RTF factor array.
    pub fn factors(&self) -> Result<[f64; HOURS_PER_DAY], MeprError> {
        let arr = match *self {
            Self::NonSolarLightweight => RTF_NON_SOLAR_LIGHT,
            Self::NonSolarMediumweight => RTF_NON_SOLAR_MEDIUM,
            Self::NonSolarHeavyweight => RTF_NON_SOLAR_HEAVY,
            Self::SolarLightweight => RTF_SOLAR_LIGHT,
            Self::SolarMediumweight => RTF_SOLAR_MEDIUM,
            Self::SolarHeavyweight => RTF_SOLAR_HEAVY,
            Self::Custom(custom) => custom,
        };
        validate_unit_series(&arr, "rtf")?;
        Ok(arr)
    }
}

/// Zone internal heat gains from occupancy, lighting, and equipment with 24-hour schedules.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InternalLoad {
    /// Design peak occupant count (`>= 0`).
    pub occupants: f64,
    /// Sensible heat gain per occupant in watts (`W`, default `75.0`).
    pub sensible_per_person_w: f64,
    /// Latent heat gain per occupant in watts (`W`, default `55.0`).
    pub latent_per_person_w: f64,
    /// Hourly occupancy diversity schedule in `0.0..=1.0`.
    pub occupancy_schedule: [f64; HOURS_PER_DAY],
    /// Installed lighting power in watts (`W`).
    pub lighting_w: f64,
    /// Hourly lighting diversity schedule in `0.0..=1.0`.
    pub lighting_schedule: [f64; HOURS_PER_DAY],
    /// Installed plug/process equipment sensible power in watts (`W`).
    pub equipment_w: f64,
    /// Installed equipment latent moisture load in watts (`W`).
    pub equipment_latent_w: f64,
    /// Hourly equipment diversity schedule in `0.0..=1.0`.
    pub equipment_schedule: [f64; HOURS_PER_DAY],
}

impl Default for InternalLoad {
    fn default() -> Self {
        Self {
            occupants: 0.0,
            sensible_per_person_w: 75.0,
            latent_per_person_w: 55.0,
            occupancy_schedule: [1.0; HOURS_PER_DAY],
            lighting_w: 0.0,
            lighting_schedule: [1.0; HOURS_PER_DAY],
            equipment_w: 0.0,
            equipment_latent_w: 0.0,
            equipment_schedule: [1.0; HOURS_PER_DAY],
        }
    }
}

impl InternalLoad {
    /// Validates all internal gain rates and 24-hour schedules.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_negative(self.occupants, "occupants")?;
        check_non_negative(self.sensible_per_person_w, "sensible_per_person_w")?;
        check_non_negative(self.latent_per_person_w, "latent_per_person_w")?;
        check_non_negative(self.lighting_w, "lighting_w")?;
        check_non_negative(self.equipment_w, "equipment_w")?;
        check_non_negative(self.equipment_latent_w, "equipment_latent_w")?;
        validate_schedule(&self.occupancy_schedule, "occupancy_schedule")?;
        validate_schedule(&self.lighting_schedule, "lighting_schedule")?;
        validate_schedule(&self.equipment_schedule, "equipment_schedule")?;
        Ok(())
    }
}

/// Conditioned building thermal zone specification for cooling and heating load analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ThermalZone {
    /// Zone identifier or name.
    pub name: String,
    /// Zone exterior thermal envelope.
    pub envelope: ZoneEnvelope,
    /// Conditioned floor area in `m^2`.
    pub floor_area_m2: f64,
    /// Indoor cooling design dry-bulb temperature in degrees Celsius (`°C`).
    pub indoor_cooling_db_c: f64,
    /// Indoor cooling design relative humidity in `0.0..=1.0`.
    pub indoor_cooling_rh: f64,
    /// Indoor heating design dry-bulb temperature in degrees Celsius (`°C`).
    pub indoor_heating_db_c: f64,
    /// Occupancy, lighting, and equipment internal gains.
    pub internal_load: InternalLoad,
    /// Mechanical outdoor ventilation volumetric flow rate in `m^3/s`.
    pub ventilation_m3_s: f64,
    /// Uncontrolled envelope infiltration volumetric flow rate in `m^3/s`.
    pub infiltration_m3_s: f64,
    /// Hourly ventilation operation schedule in `0.0..=1.0`.
    pub ventilation_schedule: [f64; HOURS_PER_DAY],
}

impl ThermalZone {
    /// Creates and validates a [`ThermalZone`] with full-time (`1.0`) ventilation schedule.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: impl Into<String>,
        envelope: ZoneEnvelope,
        floor_area_m2: f64,
        indoor_cooling_db_c: f64,
        indoor_cooling_rh: f64,
        indoor_heating_db_c: f64,
        internal_load: InternalLoad,
        ventilation_m3_s: f64,
        infiltration_m3_s: f64,
    ) -> Result<Self, MeprError> {
        let zone = Self {
            name: name.into(),
            envelope,
            floor_area_m2,
            indoor_cooling_db_c,
            indoor_cooling_rh,
            indoor_heating_db_c,
            internal_load,
            ventilation_m3_s,
            infiltration_m3_s,
            ventilation_schedule: [1.0; HOURS_PER_DAY],
        };
        zone.validate()?;
        Ok(zone)
    }

    /// Validates zone geometry, envelope, setpoints, internal loads, and airflows.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.name, "name")?;
        self.envelope.validate()?;
        check_positive(self.floor_area_m2, "floor_area_m2")?;
        check_range(
            self.indoor_cooling_db_c,
            -100.0,
            100.0,
            "indoor_cooling_db_c",
        )?;
        check_unit_interval(self.indoor_cooling_rh, "indoor_cooling_rh")?;
        check_range(
            self.indoor_heating_db_c,
            -100.0,
            100.0,
            "indoor_heating_db_c",
        )?;
        self.internal_load.validate()?;
        check_non_negative(self.ventilation_m3_s, "ventilation_m3_s")?;
        check_non_negative(self.infiltration_m3_s, "infiltration_m3_s")?;
        validate_schedule(&self.ventilation_schedule, "ventilation_schedule")?;
        Ok(())
    }
}

/// Site design climate, solar model, CTS/RTF series, and radiative split configuration for RTS.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RtsConfig {
    /// Site latitude in decimal degrees (`-90.0..=90.0`, positive north).
    pub latitude_deg: f64,
    /// Site longitude in decimal degrees (`-180.0..=180.0`, positive east).
    pub longitude_deg: f64,
    /// Site elevation above mean sea level in meters (`-500.0..=9000.0`).
    pub elevation_m: f64,
    /// Design day of year (`1..=365`).
    pub day_of_year: u16,
    /// Peak outdoor cooling design dry-bulb temperature (`°C`).
    pub outdoor_cooling_db_c: f64,
    /// Coincident outdoor cooling design wet-bulb temperature (`°C`).
    pub outdoor_cooling_wb_c: f64,
    /// Daily outdoor dry-bulb temperature range (`°C`, `>= 0`).
    pub daily_temp_range_c: f64,
    /// Outdoor winter design dry-bulb temperature (`°C`) for steady-state heating load.
    pub outdoor_heating_db_c: f64,
    /// Optional explicit 24-hour outdoor dry-bulb profile (`°C`) overriding ASHRAE Table 6 curve.
    pub outdoor_hourly_db_c: Option<[f64; HOURS_PER_DAY]>,
    /// Optional explicit 24-hour outdoor relative humidity profile (`0.0..=1.0`).
    pub outdoor_hourly_rh: Option<[f64; HOURS_PER_DAY]>,
    /// Clear-sky solar attenuation model.
    pub clear_sky_model: ClearSkyModel,
    /// Foreground ground solar reflectance in `0.0..=1.0` (default `0.2`).
    pub ground_reflectance: f64,
    /// Long-wave sky radiation temperature depression on horizontal roofs in kelvins (`K`, default `3.9`).
    pub roof_long_wave_drop_k: f64,
    /// Default CTS factors for exterior walls without per-surface override.
    pub wall_cts: ConductionTimeSeries,
    /// Default CTS factors for roofs without per-surface override.
    pub roof_cts: ConductionTimeSeries,
    /// Non-solar RTF factors applied to radiative fractions of internal gains (and envelope if split).
    pub non_solar_rtf: RadiantTimeFactors,
    /// Solar RTF factors applied to radiative fraction of glazing solar heat gain.
    pub solar_rtf: RadiantTimeFactors,
    /// Radiative fraction of transmitted/absorbed glazing solar gain (`0.0..=1.0`, default `0.85`).
    pub solar_radiative_fraction: f64,
    /// Radiative fraction of occupant sensible gain (`0.0..=1.0`, default `0.60`).
    pub people_radiative_fraction: f64,
    /// Radiative fraction of lighting gain (`0.0..=1.0`, default `0.59`).
    pub lighting_radiative_fraction: f64,
    /// Radiative fraction of equipment sensible gain (`0.0..=1.0`, default `0.30`).
    pub equipment_radiative_fraction: f64,
    /// Radiative fraction of envelope conductive gain passed through `non_solar_rtf` (default `0.0`).
    pub envelope_radiative_fraction: f64,
}

impl Default for RtsConfig {
    fn default() -> Self {
        Self {
            latitude_deg: 45.0,
            longitude_deg: 0.0,
            elevation_m: 0.0,
            day_of_year: 202,
            outdoor_cooling_db_c: 32.0,
            outdoor_cooling_wb_c: 21.0,
            daily_temp_range_c: 10.0,
            outdoor_heating_db_c: -10.0,
            outdoor_hourly_db_c: None,
            outdoor_hourly_rh: None,
            clear_sky_model: ClearSkyModel::default(),
            ground_reflectance: 0.2,
            roof_long_wave_drop_k: 3.9,
            wall_cts: ConductionTimeSeries::Mediumweight,
            roof_cts: ConductionTimeSeries::Mediumweight,
            non_solar_rtf: RadiantTimeFactors::NonSolarMediumweight,
            solar_rtf: RadiantTimeFactors::SolarMediumweight,
            solar_radiative_fraction: 0.85,
            people_radiative_fraction: 0.60,
            lighting_radiative_fraction: 0.59,
            equipment_radiative_fraction: 0.30,
            envelope_radiative_fraction: 0.0,
        }
    }
}

impl RtsConfig {
    /// Constructs an [`RtsConfig`] initialized from a [`ClimateDesignPack`].
    pub fn from_climate_pack(
        pack: &ClimateDesignPack,
        longitude_deg: f64,
        day_of_year: u16,
        daily_temp_range_c: f64,
    ) -> Result<Self, MeprError> {
        pack.validate()?;
        let cfg = Self {
            latitude_deg: pack.latitude_deg,
            longitude_deg,
            elevation_m: pack.elevation_m,
            day_of_year,
            outdoor_cooling_db_c: pack.cooling_db_c,
            outdoor_cooling_wb_c: pack.cooling_wb_c,
            daily_temp_range_c,
            outdoor_heating_db_c: pack.heating_db_c,
            ..Self::default()
        };
        cfg.validate()?;
        Ok(cfg)
    }

    /// Computes site barometric pressure in pascals (`Pa`) per ASHRAE Fundamentals Eq. 3.
    pub fn atmospheric_pressure_pa(&self) -> Result<f64, MeprError> {
        check_range(self.elevation_m, -500.0, 9000.0, "elevation_m")?;
        let factor = 1.0 - ELEVATION_COEFF * self.elevation_m;
        Ok(STANDARD_ATMOSPHERIC_PA * factor.powf(ELEVATION_EXP))
    }

    /// Validates all climate, solar, CTS/RTF, and radiative split parameters.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_range(self.latitude_deg, -90.0, 90.0, "latitude_deg")?;
        check_range(self.longitude_deg, -180.0, 180.0, "longitude_deg")?;
        check_range(self.elevation_m, -500.0, 9000.0, "elevation_m")?;
        if !(1..=365).contains(&self.day_of_year) {
            return Err(MeprError::OutOfRange(format!(
                "day_of_year must be within 1..=365, got {}",
                self.day_of_year
            )));
        }
        check_range(
            self.outdoor_cooling_db_c,
            -100.0,
            100.0,
            "outdoor_cooling_db_c",
        )?;
        check_range(
            self.outdoor_cooling_wb_c,
            -100.0,
            100.0,
            "outdoor_cooling_wb_c",
        )?;
        if self.outdoor_cooling_wb_c > self.outdoor_cooling_db_c {
            return Err(MeprError::InvalidParameter(format!(
                "outdoor_cooling_wb_c ({}) must not exceed outdoor_cooling_db_c ({})",
                self.outdoor_cooling_wb_c, self.outdoor_cooling_db_c
            )));
        }
        check_non_negative(self.daily_temp_range_c, "daily_temp_range_c")?;
        check_range(
            self.outdoor_heating_db_c,
            -100.0,
            100.0,
            "outdoor_heating_db_c",
        )?;
        if let Some(hourly_db) = &self.outdoor_hourly_db_c {
            for (idx, &t) in hourly_db.iter().enumerate() {
                check_range(t, -100.0, 100.0, &format!("outdoor_hourly_db_c[{idx}]"))?;
            }
        }
        if let Some(hourly_rh) = &self.outdoor_hourly_rh {
            validate_schedule(hourly_rh, "outdoor_hourly_rh")?;
        }
        self.clear_sky_model.validate()?;
        check_unit_interval(self.ground_reflectance, "ground_reflectance")?;
        check_non_negative(self.roof_long_wave_drop_k, "roof_long_wave_drop_k")?;
        let _ = self.wall_cts.factors()?;
        let _ = self.roof_cts.factors()?;
        let _ = self.non_solar_rtf.factors()?;
        let _ = self.solar_rtf.factors()?;
        check_unit_interval(self.solar_radiative_fraction, "solar_radiative_fraction")?;
        check_unit_interval(self.people_radiative_fraction, "people_radiative_fraction")?;
        check_unit_interval(
            self.lighting_radiative_fraction,
            "lighting_radiative_fraction",
        )?;
        check_unit_interval(
            self.equipment_radiative_fraction,
            "equipment_radiative_fraction",
        )?;
        check_unit_interval(
            self.envelope_radiative_fraction,
            "envelope_radiative_fraction",
        )?;
        Ok(())
    }
}

/// Cooling load breakdown at a single hour (`0..=23`) in watts (`W`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HourlyLoad {
    /// Hour of the design day (`0..=23`).
    pub hour: u8,
    /// Total zone sensible cooling load in watts (`W`).
    pub sensible_w: f64,
    /// Total zone latent cooling load in watts (`W`).
    pub latent_w: f64,
    /// Total zone cooling load (`sensible_w + latent_w`) in watts (`W`).
    pub total_w: f64,
    /// Envelope conduction cooling load (opaque walls, roofs, glazing, floor) in watts (`W`).
    pub envelope_w: f64,
    /// Glazing solar cooling load after solar RTF convolution in watts (`W`).
    pub solar_w: f64,
    /// Internal cooling load (people, lighting, equipment, sensible + latent) in watts (`W`).
    pub internal_w: f64,
    /// Ventilation and infiltration cooling load (sensible + latent) in watts (`W`).
    pub ventilation_w: f64,
    /// Internal sensible cooling load component in watts (`W`).
    pub internal_sensible_w: f64,
    /// Internal latent cooling load component in watts (`W`).
    pub internal_latent_w: f64,
    /// Ventilation and infiltration sensible load component in watts (`W`).
    pub ventilation_sensible_w: f64,
    /// Ventilation and infiltration latent load component in watts (`W`).
    pub ventilation_latent_w: f64,
}

impl Default for HourlyLoad {
    fn default() -> Self {
        Self {
            hour: 0,
            sensible_w: 0.0,
            latent_w: 0.0,
            total_w: 0.0,
            envelope_w: 0.0,
            solar_w: 0.0,
            internal_w: 0.0,
            ventilation_w: 0.0,
            internal_sensible_w: 0.0,
            internal_latent_w: 0.0,
            ventilation_sensible_w: 0.0,
            ventilation_latent_w: 0.0,
        }
    }
}

/// 24-hour cooling load profile and peak design summary for a [`ThermalZone`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ZoneLoadSummary {
    /// Zone identifier.
    pub zone_name: String,
    /// Hourly cooling loads for hours `0..=23`.
    pub hourly: [HourlyLoad; HOURS_PER_DAY],
    /// Peak hourly sensible cooling load in watts (`W`).
    pub peak_sensible_w: f64,
    /// Hour (`0..=23`) of peak sensible cooling load.
    pub peak_sensible_hour: u8,
    /// Peak hourly latent cooling load in watts (`W`).
    pub peak_latent_w: f64,
    /// Hour (`0..=23`) of peak latent cooling load.
    pub peak_latent_hour: u8,
    /// Peak hourly total cooling load in watts (`W`).
    pub peak_total_w: f64,
    /// Hour (`0..=23`) of peak total cooling load.
    pub peak_hour: u8,
    /// Steady-state design heating load in watts (`W`, zero solar/internal credit).
    pub design_heating_load_w: f64,
    /// Integrated 24-hour cooling energy (`sum(total_w)`) in watt-hours (`Wh`).
    pub total_cooling_24h_wh: f64,
}

/// Applies 24-hour periodic Conduction Time Series (CTS) convolution:
/// `q_cond[t] = sum_{n=0}^{23} cts[n] * ua_delta_t[(t + 24 - n) % 24]`.
#[must_use]
pub fn convolve_cts(
    ua_delta_t: &[f64; HOURS_PER_DAY],
    cts: &[f64; HOURS_PER_DAY],
) -> [f64; HOURS_PER_DAY] {
    let mut out = [0.0; HOURS_PER_DAY];
    for (t, slot) in out.iter_mut().enumerate() {
        let mut sum = 0.0;
        for (n, &c_n) in cts.iter().enumerate() {
            let idx = (t + HOURS_PER_DAY - n) % HOURS_PER_DAY;
            sum += c_n * ua_delta_t[idx];
        }
        *slot = sum;
    }
    out
}

/// Applies 24-hour periodic Radiant Time Factor (RTF) convolution:
/// `q_cool[t] = convective[t] + sum_{n=0}^{23} rtf[n] * radiative[(t + 24 - n) % 24]`.
#[must_use]
pub fn convolve_rtf(
    convective: &[f64; HOURS_PER_DAY],
    radiative: &[f64; HOURS_PER_DAY],
    rtf: &[f64; HOURS_PER_DAY],
) -> [f64; HOURS_PER_DAY] {
    let delayed = convolve_cts(radiative, rtf);
    let mut out = [0.0; HOURS_PER_DAY];
    for t in 0..HOURS_PER_DAY {
        out[t] = convective[t] + delayed[t];
    }
    out
}

/// Generates a 24-hour outdoor dry-bulb profile (`°C`) using ASHRAE Table 6 daily range fractions.
pub fn ashrae_hourly_dry_bulb(
    peak_db_c: f64,
    daily_range_c: f64,
) -> Result<[f64; HOURS_PER_DAY], MeprError> {
    check_range(peak_db_c, -100.0, 100.0, "peak_db_c")?;
    check_non_negative(daily_range_c, "daily_range_c")?;
    let mut profile = [0.0; HOURS_PER_DAY];
    for t in 0..HOURS_PER_DAY {
        profile[t] = peak_db_c - ASHRAE_DAILY_RANGE_FRACTIONS[t] * daily_range_c;
    }
    Ok(profile)
}

/// Computes humidity ratio `W` (`kg/kg` dry air) from dry-bulb (`°C`), wet-bulb (`°C`),
/// and barometric pressure (`Pa`) using the ASHRAE psychrometric energy balance.
pub fn humidity_ratio_from_db_wb(t_db_c: f64, t_wb_c: f64, p_pa: f64) -> Result<f64, MeprError> {
    check_range(t_db_c, -100.0, 200.0, "t_db_c")?;
    check_range(t_wb_c, -100.0, 200.0, "t_wb_c")?;
    check_positive(p_pa, "p_pa")?;
    if t_wb_c > t_db_c {
        return Err(MeprError::InvalidParameter(format!(
            "t_wb_c ({t_wb_c}) must not exceed t_db_c ({t_db_c})"
        )));
    }
    let p_ws_wb = saturation_vapor_pressure_pa(t_wb_c)?;
    if p_ws_wb >= p_pa {
        return Err(MeprError::OutOfRange(format!(
            "wet-bulb saturation vapor pressure ({p_ws_wb} Pa) must be less than total pressure ({p_pa} Pa)"
        )));
    }
    let ws_wb = HUMIDITY_RATIO_COEFF * p_ws_wb / (p_pa - p_ws_wb);
    let w = if t_wb_c < 0.0 {
        let denom = 2830.0 + 1.86 * t_db_c - 2.1 * t_wb_c;
        check_positive(denom, "psychrometric_ice_denominator")?;
        ((2830.0 - 0.24 * t_wb_c) * ws_wb - 1.006 * (t_db_c - t_wb_c)) / denom
    } else {
        let denom = 2501.0 + 1.86 * t_db_c - 4.186 * t_wb_c;
        check_positive(denom, "psychrometric_liquid_denominator")?;
        ((2501.0 - 2.326 * t_wb_c) * ws_wb - 1.006 * (t_db_c - t_wb_c)) / denom
    };
    if !w.is_finite() || w < 0.0 {
        return Err(MeprError::OutOfRange(format!(
            "dry-bulb ({t_db_c} C) and wet-bulb ({t_wb_c} C) yield unphysical humidity ratio ({w})"
        )));
    }
    Ok(w)
}

/// Computes steady-state design heating load in watts (`W`) with zero solar or internal heat credit.
pub fn design_heating_load(zone: &ThermalZone, config: &RtsConfig) -> Result<f64, MeprError> {
    zone.validate()?;
    config.validate()?;
    let p_pa = config.atmospheric_pressure_pa()?;
    let dt_ambient = (zone.indoor_heating_db_c - config.outdoor_heating_db_c).max(0.0);

    let mut q_env = 0.0;
    for wall in &zone.envelope.walls {
        q_env += wall.assembly.u_value()? * wall.area_m2 * dt_ambient;
    }
    for roof in &zone.envelope.roofs {
        q_env += roof.assembly.u_value()? * roof.area_m2 * dt_ambient;
    }
    for glass in &zone.envelope.glazing {
        q_env += glass.assembly.u_value_w_m2_k * glass.area_m2 * dt_ambient;
    }
    for floor in &zone.envelope.floors {
        let ua = floor.ua_w_per_k()?;
        let dt_floor = match floor.exposure {
            FloorExposure::Ambient => dt_ambient,
            FloorExposure::BoundaryTemp { temp_c } => (zone.indoor_heating_db_c - temp_c).max(0.0),
            FloorExposure::SlabOnGrade { ground_temp_c, .. } => {
                let t_bound = ground_temp_c.unwrap_or(config.outdoor_heating_db_c);
                (zone.indoor_heating_db_c - t_bound).max(0.0)
            }
        };
        q_env += ua * dt_floor;
    }

    let airflow_m3_s = zone.ventilation_m3_s + zone.infiltration_m3_s;
    let q_vent = if airflow_m3_s > 0.0 && dt_ambient > 0.0 {
        let v_out = specific_volume_m3_per_kg(config.outdoor_heating_db_c, 0.0, p_pa)?;
        let m_da = airflow_m3_s / v_out;
        let dh_kj_kg = enthalpy_kj_per_kg(zone.indoor_heating_db_c, 0.0)
            - enthalpy_kj_per_kg(config.outdoor_heating_db_c, 0.0);
        m_da * 1000.0 * dh_kj_kg.max(0.0)
    } else {
        0.0
    };

    let total_heat = q_env + q_vent;
    check_finite(total_heat, "design_heating_load_w")?;
    Ok(total_heat)
}

fn sol_air_hourly(
    outdoor_db: &[f64; HOURS_PER_DAY],
    irradiance: &[crate::solar::SolarIrradiance; HOURS_PER_DAY],
    solar_absorptance: f64,
    r_out_m2_k_w: f64,
    tilt_deg: f64,
    roof_long_wave_drop_k: f64,
) -> [f64; HOURS_PER_DAY] {
    let sky_factor = if tilt_deg >= 90.0 {
        0.0
    } else {
        tilt_deg.to_radians().cos().max(0.0)
    };
    let lw_drop = if r_out_m2_k_w > 0.0 {
        roof_long_wave_drop_k * sky_factor
    } else {
        0.0
    };
    let mut t_sol = [0.0; HOURS_PER_DAY];
    for t in 0..HOURS_PER_DAY {
        t_sol[t] = outdoor_db[t]
            + solar_absorptance * irradiance[t].total_tilted_w_m2 * r_out_m2_k_w
            - lw_drop;
    }
    t_sol
}

/// Solves 24-hour ASHRAE Radiant Time Series (RTS) cooling loads and steady-state heating load.
pub fn solve_rts(zone: &ThermalZone, config: &RtsConfig) -> Result<ZoneLoadSummary, MeprError> {
    zone.validate()?;
    config.validate()?;

    let p_pa = config.atmospheric_pressure_pa()?;
    let indoor_state =
        MoistAirState::from_db_rh(zone.indoor_cooling_db_c, zone.indoor_cooling_rh, p_pa)?;

    let outdoor_db = match config.outdoor_hourly_db_c {
        Some(arr) => arr,
        None => ashrae_hourly_dry_bulb(config.outdoor_cooling_db_c, config.daily_temp_range_c)?,
    };

    let mut outdoor_w = [0.0; HOURS_PER_DAY];
    match config.outdoor_hourly_rh {
        Some(rhs) => {
            for t in 0..HOURS_PER_DAY {
                outdoor_w[t] = humidity_ratio_from_rh(outdoor_db[t], rhs[t], p_pa)?;
            }
        }
        None => {
            let w_design = humidity_ratio_from_db_wb(
                config.outdoor_cooling_db_c,
                config.outdoor_cooling_wb_c,
                p_pa,
            )?;
            outdoor_w = [w_design; HOURS_PER_DAY];
        }
    }

    let default_wall_cts = config.wall_cts.factors()?;
    let default_roof_cts = config.roof_cts.factors()?;
    let non_solar_rtf = config.non_solar_rtf.factors()?;
    let solar_rtf = config.solar_rtf.factors()?;

    let mut envelope_gain = [0.0; HOURS_PER_DAY];

    // Opaque exterior walls (CTS)
    for wall in &zone.envelope.walls {
        let orient = SurfaceOrientation::new(wall.tilt_deg, wall.azimuth_deg)?;
        let irr = hourly_clear_sky_irradiance(
            config.latitude_deg,
            config.longitude_deg,
            config.day_of_year,
            orient,
            config.ground_reflectance,
            &config.clear_sky_model,
        )?;
        let t_sol = sol_air_hourly(
            &outdoor_db,
            &irr,
            wall.solar_absorptance,
            wall.assembly.surface_film.r_out_m2_k_w,
            wall.tilt_deg,
            config.roof_long_wave_drop_k,
        );
        let ua = wall.assembly.u_value()? * wall.area_m2;
        let mut ua_dt = [0.0; HOURS_PER_DAY];
        for t in 0..HOURS_PER_DAY {
            ua_dt[t] = ua * (t_sol[t] - zone.indoor_cooling_db_c);
        }
        let cts = match wall.thermal_mass {
            Some(mass) => ConductionTimeSeries::from_mass(mass).factors()?,
            None => default_wall_cts,
        };
        let q_cond = convolve_cts(&ua_dt, &cts);
        for t in 0..HOURS_PER_DAY {
            envelope_gain[t] += q_cond[t];
        }
    }

    // Opaque roofs (CTS)
    for roof in &zone.envelope.roofs {
        let orient = SurfaceOrientation::new(roof.tilt_deg, roof.azimuth_deg)?;
        let irr = hourly_clear_sky_irradiance(
            config.latitude_deg,
            config.longitude_deg,
            config.day_of_year,
            orient,
            config.ground_reflectance,
            &config.clear_sky_model,
        )?;
        let t_sol = sol_air_hourly(
            &outdoor_db,
            &irr,
            roof.solar_absorptance,
            roof.assembly.surface_film.r_out_m2_k_w,
            roof.tilt_deg,
            config.roof_long_wave_drop_k,
        );
        let ua = roof.assembly.u_value()? * roof.area_m2;
        let mut ua_dt = [0.0; HOURS_PER_DAY];
        for t in 0..HOURS_PER_DAY {
            ua_dt[t] = ua * (t_sol[t] - zone.indoor_cooling_db_c);
        }
        let cts = match roof.thermal_mass {
            Some(mass) => ConductionTimeSeries::from_mass(mass).factors()?,
            None => default_roof_cts,
        };
        let q_cond = convolve_cts(&ua_dt, &cts);
        for t in 0..HOURS_PER_DAY {
            envelope_gain[t] += q_cond[t];
        }
    }

    // Glazing conduction + transmitted/absorbed solar heat gain
    let mut solar_conv = [0.0; HOURS_PER_DAY];
    let mut solar_rad = [0.0; HOURS_PER_DAY];
    for glass in &zone.envelope.glazing {
        let orient = SurfaceOrientation::new(glass.tilt_deg, glass.azimuth_deg)?;
        let irr = hourly_clear_sky_irradiance(
            config.latitude_deg,
            config.longitude_deg,
            config.day_of_year,
            orient,
            config.ground_reflectance,
            &config.clear_sky_model,
        )?;
        let ua = glass.assembly.u_value_w_m2_k * glass.area_m2;
        let sol_coeff = glass.area_m2 * glass.assembly.shgc * glass.external_shading_factor;
        for t in 0..HOURS_PER_DAY {
            envelope_gain[t] += ua * (outdoor_db[t] - zone.indoor_cooling_db_c);
            let q_sol_gain = sol_coeff * irr[t].total_tilted_w_m2;
            solar_conv[t] += (1.0 - config.solar_radiative_fraction) * q_sol_gain;
            solar_rad[t] += config.solar_radiative_fraction * q_sol_gain;
        }
    }

    // Floor / slab conduction
    for floor in &zone.envelope.floors {
        let ua = floor.ua_w_per_k()?;
        for t in 0..HOURS_PER_DAY {
            let t_bound = match floor.exposure {
                FloorExposure::Ambient => outdoor_db[t],
                FloorExposure::BoundaryTemp { temp_c } => temp_c,
                FloorExposure::SlabOnGrade { ground_temp_c, .. } => {
                    ground_temp_c.unwrap_or(outdoor_db[t])
                }
            };
            envelope_gain[t] += ua * (t_bound - zone.indoor_cooling_db_c);
        }
    }

    let envelope_load = if config.envelope_radiative_fraction > 0.0 {
        let mut env_conv = [0.0; HOURS_PER_DAY];
        let mut env_rad = [0.0; HOURS_PER_DAY];
        for t in 0..HOURS_PER_DAY {
            env_conv[t] = (1.0 - config.envelope_radiative_fraction) * envelope_gain[t];
            env_rad[t] = config.envelope_radiative_fraction * envelope_gain[t];
        }
        convolve_rtf(&env_conv, &env_rad, &non_solar_rtf)
    } else {
        envelope_gain
    };

    let solar_load = convolve_rtf(&solar_conv, &solar_rad, &solar_rtf);

    // Internal gains (occupancy, lighting, equipment)
    let mut internal_conv = [0.0; HOURS_PER_DAY];
    let mut internal_rad = [0.0; HOURS_PER_DAY];
    let mut internal_latent = [0.0; HOURS_PER_DAY];
    let il = &zone.internal_load;
    for t in 0..HOURS_PER_DAY {
        let q_occ_sens = il.occupants * il.sensible_per_person_w * il.occupancy_schedule[t];
        let q_occ_lat = il.occupants * il.latent_per_person_w * il.occupancy_schedule[t];
        let q_ltg = il.lighting_w * il.lighting_schedule[t];
        let q_eq_sens = il.equipment_w * il.equipment_schedule[t];
        let q_eq_lat = il.equipment_latent_w * il.equipment_schedule[t];

        internal_conv[t] = (1.0 - config.people_radiative_fraction) * q_occ_sens
            + (1.0 - config.lighting_radiative_fraction) * q_ltg
            + (1.0 - config.equipment_radiative_fraction) * q_eq_sens;
        internal_rad[t] = config.people_radiative_fraction * q_occ_sens
            + config.lighting_radiative_fraction * q_ltg
            + config.equipment_radiative_fraction * q_eq_sens;
        internal_latent[t] = q_occ_lat + q_eq_lat;
    }
    let internal_sensible = convolve_rtf(&internal_conv, &internal_rad, &non_solar_rtf);

    // Assemble hourly records with psychrometric ventilation/infiltration loads
    let mut hourly = [HourlyLoad::default(); HOURS_PER_DAY];
    let mut peak_sensible_w = f64::NEG_INFINITY;
    let mut peak_sensible_hour = 0u8;
    let mut peak_latent_w = f64::NEG_INFINITY;
    let mut peak_latent_hour = 0u8;
    let mut peak_total_w = f64::NEG_INFINITY;
    let mut peak_hour = 0u8;
    let mut total_cooling_24h_wh = 0.0;

    let h_in = enthalpy_kj_per_kg(zone.indoor_cooling_db_c, indoor_state.humidity_ratio);
    for t in 0..HOURS_PER_DAY {
        let v_dot = zone.infiltration_m3_s + zone.ventilation_m3_s * zone.ventilation_schedule[t];
        let (vent_sens_w, vent_lat_w) = if v_dot > 0.0 {
            let v_out = specific_volume_m3_per_kg(outdoor_db[t], outdoor_w[t], p_pa)?;
            let m_da = v_dot / v_out;
            let h_out = enthalpy_kj_per_kg(outdoor_db[t], outdoor_w[t]);
            let h_out_win = enthalpy_kj_per_kg(outdoor_db[t], indoor_state.humidity_ratio);
            (
                m_da * 1000.0 * (h_out_win - h_in),
                m_da * 1000.0 * (h_out - h_out_win),
            )
        } else {
            (0.0, 0.0)
        };

        let envelope_w = envelope_load[t];
        let solar_w = solar_load[t];
        let internal_sensible_w = internal_sensible[t];
        let internal_latent_w = internal_latent[t];
        let internal_w = internal_sensible_w + internal_latent_w;
        let ventilation_w = vent_sens_w + vent_lat_w;

        let sensible_w = envelope_w + solar_w + internal_sensible_w + vent_sens_w;
        let latent_w = internal_latent_w + vent_lat_w;
        let total_w = sensible_w + latent_w;

        let hour_u8 = t as u8;
        if sensible_w > peak_sensible_w {
            peak_sensible_w = sensible_w;
            peak_sensible_hour = hour_u8;
        }
        if latent_w > peak_latent_w {
            peak_latent_w = latent_w;
            peak_latent_hour = hour_u8;
        }
        if total_w > peak_total_w {
            peak_total_w = total_w;
            peak_hour = hour_u8;
        }
        total_cooling_24h_wh += total_w;

        hourly[t] = HourlyLoad {
            hour: hour_u8,
            sensible_w,
            latent_w,
            total_w,
            envelope_w,
            solar_w,
            internal_w,
            ventilation_w,
            internal_sensible_w,
            internal_latent_w,
            ventilation_sensible_w: vent_sens_w,
            ventilation_latent_w: vent_lat_w,
        };
    }

    let design_heating_load_w = design_heating_load(zone, config)?;

    Ok(ZoneLoadSummary {
        zone_name: zone.name.clone(),
        hourly,
        peak_sensible_w,
        peak_sensible_hour,
        peak_latent_w,
        peak_latent_hour,
        peak_total_w,
        peak_hour,
        design_heating_load_w,
        total_cooling_24h_wh,
    })
}

#[cfg(test)]
mod tests {
    use super::{
        ConductionTimeSeries, InternalLoad, RadiantTimeFactors, RtsConfig, ThermalZone,
        convolve_cts, convolve_rtf, design_heating_load, humidity_ratio_from_db_wb, solve_rts,
    };
    use crate::envelope::{
        GlazingAssembly, GlazingElement, MaterialLayer, OpaqueAssembly, OpaqueWall, SurfaceFilm,
        ZoneEnvelope,
    };
    use mepr_core::{
        ClimateDesignPack, MeprError, STANDARD_ATMOSPHERIC_PA, enthalpy_kj_per_kg,
        humidity_ratio_from_rh, specific_volume_m3_per_kg, wet_bulb_c,
    };

    #[test]
    fn cts_and_rtf_24h_periodic_conservation_and_zone_energy_balance()
    -> Result<(), Box<dyn std::error::Error>> {
        // Direct CTS convolution conservation for every preset
        let mut ua_dt = [0.0; 24];
        for (h, slot) in ua_dt.iter_mut().enumerate() {
            *slot = 120.0 * (10.0 + 8.0 * ((h as f64 - 14.0) * std::f64::consts::PI / 12.0).cos());
        }
        let gain_sum: f64 = ua_dt.iter().sum();

        for cts in [
            ConductionTimeSeries::Lightweight,
            ConductionTimeSeries::Mediumweight,
            ConductionTimeSeries::Heavyweight,
        ] {
            let factors = cts.factors()?;
            let factor_sum: f64 = factors.iter().sum();
            assert!((factor_sum - 1.0).abs() < 1.0e-12);

            let q_cond = convolve_cts(&ua_dt, &factors);
            let cond_sum: f64 = q_cond.iter().sum();
            assert!((cond_sum - gain_sum).abs() < 1.0e-9);
        }

        // Direct RTF convolution conservation across all presets
        let mut conv = [0.0; 24];
        let mut rad = [0.0; 24];
        for h in 0..24 {
            let total_gain = if (8..18).contains(&h) { 2500.0 } else { 200.0 };
            conv[h] = 0.4 * total_gain;
            rad[h] = 0.6 * total_gain;
        }
        let raw_sum: f64 = conv.iter().zip(rad.iter()).map(|(c, r)| c + r).sum();
        for rtf in [
            RadiantTimeFactors::NonSolarLightweight,
            RadiantTimeFactors::NonSolarMediumweight,
            RadiantTimeFactors::NonSolarHeavyweight,
            RadiantTimeFactors::SolarLightweight,
            RadiantTimeFactors::SolarMediumweight,
            RadiantTimeFactors::SolarHeavyweight,
        ] {
            let factors = rtf.factors()?;
            assert!((factors.iter().sum::<f64>() - 1.0).abs() < 1.0e-12);
            let q_cool = convolve_rtf(&conv, &rad, &factors);
            let cool_sum: f64 = q_cool.iter().sum();
            assert!((cool_sum - raw_sum).abs() < 1.0e-9);
        }

        // End-to-end zone test: zero-solar opaque wall + internal schedule conservation
        let wall_asm = OpaqueAssembly::new(
            "Test Wall",
            vec![MaterialLayer::new("Brick", 0.20, 0.80, 1800.0, 840.0)?],
            SurfaceFilm::ashrae_wall_summer(),
        )?;
        let u_wall = wall_asm.u_value()?;
        let area_wall = 40.0;

        let mut env = ZoneEnvelope::new();
        env.walls.push(OpaqueWall::vertical(
            "North", wall_asm, area_wall, 0.0, 0.0,
        )?);

        let mut occ_sched = [0.0; 24];
        let mut ltg_sched = [0.0; 24];
        for h in 8..18 {
            occ_sched[h] = 1.0;
            ltg_sched[h] = 1.0;
        }
        let internal = InternalLoad {
            occupants: 10.0,
            sensible_per_person_w: 75.0,
            latent_per_person_w: 55.0,
            occupancy_schedule: occ_sched,
            lighting_w: 1000.0,
            lighting_schedule: ltg_sched,
            equipment_w: 500.0,
            equipment_latent_w: 0.0,
            equipment_schedule: [1.0; 24],
        };

        let zone = ThermalZone::new(
            "Office Zone",
            env,
            100.0,
            24.0,
            0.50,
            20.0,
            internal,
            0.0,
            0.0,
        )?;
        let hourly_t_out = [30.0; 24];
        let config = RtsConfig {
            outdoor_hourly_db_c: Some(hourly_t_out),
            roof_long_wave_drop_k: 0.0,
            ..RtsConfig::default()
        };

        let summary = solve_rts(&zone, &config)?;

        // With solar_absorptance=0 and constant T_out=30 C, T_in=24 C:
        // 24h envelope sum = 24 * U * A * 6
        let env_sum: f64 = summary.hourly.iter().map(|h| h.envelope_w).sum();
        let expected_env_sum = 24.0 * u_wall * area_wall * (30.0 - 24.0);
        assert!((env_sum - expected_env_sum).abs() < 1.0e-8);

        // 24h internal cooling sum == 24h internal heat gain sum
        let int_sum: f64 = summary.hourly.iter().map(|h| h.internal_w).sum();
        let expected_int_sum = 10.0 * (10.0 * (75.0 + 55.0) + 1000.0) + 24.0 * 500.0;
        assert!((int_sum - expected_int_sum).abs() < 1.0e-8);

        // Every hour obeys total == sensible + latent == envelope + solar + internal + ventilation
        for h in &summary.hourly {
            assert!((h.total_w - (h.sensible_w + h.latent_w)).abs() < 1.0e-10);
            assert!(
                (h.total_w - (h.envelope_w + h.solar_w + h.internal_w + h.ventilation_w)).abs()
                    < 1.0e-10
            );
        }
        Ok(())
    }

    #[test]
    fn steady_state_design_heating_load_and_ventilation_psychrometrics()
    -> Result<(), Box<dyn std::error::Error>> {
        // Exact analytical steady-state heating check with zero solar/internal credit
        let wall_asm = OpaqueAssembly::new(
            "Wall",
            vec![MaterialLayer::new("Core", 0.25, 0.50, 1000.0, 900.0)?],
            SurfaceFilm::new(0.12, 0.03)?,
        )?;
        // R_wall = 0.12 + 0.50 + 0.03 = 0.65 -> U_wall = 1 / 0.65
        let glass_asm = GlazingAssembly::from_shgc("Triple", 1.25, 0.40, 0.55)?;

        let mut env = ZoneEnvelope::new();
        env.walls
            .push(OpaqueWall::vertical("South", wall_asm, 65.0, 180.0, 0.6)?);
        env.glazing
            .push(GlazingElement::window("South Win", glass_asm, 20.0, 180.0)?);

        // Large internal load must NOT reduce steady-state heating load
        let internal = InternalLoad {
            occupants: 20.0,
            lighting_w: 5000.0,
            equipment_w: 3000.0,
            ..InternalLoad::default()
        };

        let zone = ThermalZone::new(
            "Heated Zone",
            env,
            100.0,
            24.0,
            0.50,
            21.0,
            internal,
            0.20,
            0.05,
        )?;

        let pack = ClimateDesignPack::iso_temperate_baseline();
        let config = RtsConfig::from_climate_pack(&pack, 0.0, 202, 10.0)?;
        let q_heat = design_heating_load(&zone, &config)?;

        let dt = 21.0 - (-10.0); // 31 K
        let ua_expected = 65.0 / 0.65 + 20.0 * 1.25; // 100 + 25 = 125 W/K
        let v_out = specific_volume_m3_per_kg(-10.0, 0.0, STANDARD_ATMOSPHERIC_PA)?;
        let m_da = 0.25 / v_out;
        let q_vent_expected =
            m_da * 1000.0 * (enthalpy_kj_per_kg(21.0, 0.0) - enthalpy_kj_per_kg(-10.0, 0.0));
        let expected_total = ua_expected * dt + q_vent_expected;

        assert!((q_heat - expected_total).abs() < 1.0e-9);

        // Check humidity_ratio_from_db_wb against mepr_core::psychro wet_bulb_c roundtrip
        let w_ref = humidity_ratio_from_rh(32.0, 0.45, STANDARD_ATMOSPHERIC_PA)?;
        let twb = wet_bulb_c(32.0, 0.45, STANDARD_ATMOSPHERIC_PA)?;
        let w_inv = humidity_ratio_from_db_wb(32.0, twb, STANDARD_ATMOSPHERIC_PA)?;
        assert!((w_inv - w_ref).abs() < 1.0e-7);

        // Full cooling solve with ventilation + glazing solar
        let cooling_summary = solve_rts(&zone, &config)?;
        assert!(cooling_summary.peak_total_w > 0.0);
        assert!((cooling_summary.design_heating_load_w - q_heat).abs() < 1.0e-9);
        assert!(cooling_summary.hourly[14].ventilation_latent_w > 0.0);
        assert!(cooling_summary.hourly[12].solar_w > 0.0);
        Ok(())
    }

    #[test]
    fn rts_mass_attenuation_subzero_psychro_and_validation()
    -> Result<(), Box<dyn std::error::Error>> {
        // Heavyweight mass produces lower peak cooling load than lightweight mass for identical gain pulse
        let mut pulse = [0.0; 24];
        pulse[12] = 10_000.0;
        let light = convolve_cts(&pulse, &ConductionTimeSeries::Lightweight.factors()?);
        let heavy = convolve_cts(&pulse, &ConductionTimeSeries::Heavyweight.factors()?);
        let light_peak = light.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let heavy_peak = heavy.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(heavy_peak < light_peak);
        assert!((light.iter().sum::<f64>() - 10_000.0).abs() < 1.0e-9);
        assert!((heavy.iter().sum::<f64>() - 10_000.0).abs() < 1.0e-9);

        // Sub-zero wet-bulb humidity ratio inversion roundtrip
        let w_sub = humidity_ratio_from_rh(5.0, 0.30, STANDARD_ATMOSPHERIC_PA)?;
        let twb_sub = wet_bulb_c(5.0, 0.30, STANDARD_ATMOSPHERIC_PA)?;
        assert!(twb_sub < 0.0);
        let w_sub_inv = humidity_ratio_from_db_wb(5.0, twb_sub, STANDARD_ATMOSPHERIC_PA)?;
        assert!((w_sub_inv - w_sub).abs() < 1.0e-7);

        let bad_cts = ConductionTimeSeries::Custom([0.05; 24]);
        assert!(matches!(
            bad_cts.factors(),
            Err(MeprError::InvalidParameter(_))
        ));
        let bad_rtf = RadiantTimeFactors::Custom([0.0; 24]);
        assert!(matches!(
            bad_rtf.factors(),
            Err(MeprError::InvalidParameter(_))
        ));
        let bad_cfg = RtsConfig {
            outdoor_cooling_wb_c: 35.0,
            outdoor_cooling_db_c: 30.0,
            ..RtsConfig::default()
        };
        assert!(matches!(
            bad_cfg.validate(),
            Err(MeprError::InvalidParameter(_))
        ));
        Ok(())
    }
}
