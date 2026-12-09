//! Building envelope steady-state and ASHRAE Radiant Time Series (RTS) 24-hour cooling and
//! heating load solver, solar irradiation, and OTTV/RTTV envelope thermal transfer checks.

#![forbid(unsafe_code)]

mod validate;

pub mod daylight;
pub mod envelope;
pub mod iso52016;
pub mod ottv;
pub mod rts;
pub mod solar;

pub use daylight::{
    DaylightAutonomyResult, DaylightConfig, DaylightSensorPoint, evaluate_daylight_autonomy,
};
pub use envelope::{
    FloorElement, FloorExposure, GlazingAssembly, GlazingElement, GlazingKind, MaterialLayer,
    OpaqueAssembly, OpaqueWall, RoofElement, SurfaceFilm, ThermalMass, ZoneEnvelope,
};
pub use iso52016::{Iso52016AnnualResult, Iso52016Config, solve_iso52016_annual};
pub use ottv::{
    CompassDirection, OrientationSolarFactors, OttvConfig, OttvReport, RttvReport, evaluate_ottv,
    evaluate_rttv,
};
pub use rts::{
    ConductionTimeSeries, HourlyLoad, InternalLoad, RadiantTimeFactors, RtsConfig, ThermalZone,
    ZoneLoadSummary, ashrae_hourly_dry_bulb, convolve_cts, convolve_rtf, design_heating_load,
    humidity_ratio_from_db_wb, solve_rts,
};
pub use solar::{
    ClearSkyModel, SolarIrradiance, SolarPosition, SurfaceOrientation, apparent_solar_hour,
    clear_sky_irradiance, equation_of_time_min, hourly_clear_sky_irradiance, solar_declination_deg,
    solar_position,
};
