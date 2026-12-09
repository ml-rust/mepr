//! Canonical SI MEP types, ASHRAE psychrometrics (saturation vapor pressure, humidity ratio,
//! enthalpy, dew point, wet-bulb, moist air density), fluid/duct/pipe/envelope primitives, and
//! config-driven regional climate and design packs.

pub mod climate;
pub mod error;
pub mod fluid;
pub mod psychro;
pub mod weather;

pub use climate::ClimateDesignPack;
pub use error::MeprError;
pub use fluid::{FluidSpec, PipeRoughness, reynolds_number, swamee_jain_friction};
pub use psychro::{
    MoistAirState, STANDARD_ATMOSPHERIC_PA, dew_point_c, enthalpy_kj_per_kg,
    humidity_ratio_from_rh, moist_air_density_kg_m3, saturation_vapor_pressure_pa,
    specific_volume_m3_per_kg, wet_bulb_c,
};
pub use weather::{
    HOURS_PER_YEAR, HourlyWeatherRecord, WeatherSiteMetadata, WeatherYear, parse_epw, parse_tmy3,
    synthetic_bestest_denver_weather,
};
