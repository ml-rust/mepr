//! Pure-Rust ASHRAE clear-sky solar geometry and surface irradiance calculations in SI units.

use std::f64::consts::PI;

use mepr_core::MeprError;
use serde::{Deserialize, Serialize};

use crate::validate::{check_finite, check_positive, check_range, check_unit_interval};

const SOLAR_CONSTANT_W_M2: f64 = 1367.0;
const DAYS_IN_YEAR: f64 = 365.0;

/// Monthly ASHRAE clear-sky solar radiation parameters `(day_of_year, A [W/m^2], B, C)`.
const ASHRAE_ABC_TABLE: [(f64, f64, f64, f64); 12] = [
    (21.0, 1230.0, 0.142, 0.058),
    (52.0, 1215.0, 0.144, 0.060),
    (80.0, 1186.0, 0.156, 0.071),
    (111.0, 1136.0, 0.180, 0.097),
    (141.0, 1104.0, 0.196, 0.121),
    (172.0, 1088.0, 0.205, 0.134),
    (202.0, 1085.0, 0.207, 0.136),
    (233.0, 1107.0, 0.201, 0.122),
    (264.0, 1151.0, 0.177, 0.092),
    (294.0, 1192.0, 0.160, 0.073),
    (325.0, 1220.0, 0.149, 0.063),
    (355.0, 1233.0, 0.142, 0.057),
];

/// ASHRAE clear-sky atmospheric attenuation model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum ClearSkyModel {
    /// ASHRAE monthly `(A, B, C)` clear-sky model scaled by atmospheric `clearness_number`.
    AshraeAbc {
        /// Atmospheric clearness multiplier (`> 0`, standard sea-level clear sky = `1.0`).
        clearness_number: f64,
    },
    /// ASHRAE optical-depth `(tau_b, tau_d)` clear-sky model (ASHRAE Fundamentals Ch. 14).
    AshraeTau {
        /// Beam pseudo-optical depth (`> 0`).
        tau_b: f64,
        /// Diffuse pseudo-optical depth (`> 0`).
        tau_d: f64,
    },
}

impl Default for ClearSkyModel {
    fn default() -> Self {
        Self::AshraeAbc {
            clearness_number: 1.0,
        }
    }
}

impl ClearSkyModel {
    /// Validates atmospheric attenuation parameters.
    pub fn validate(&self) -> Result<(), MeprError> {
        match *self {
            Self::AshraeAbc { clearness_number } => {
                check_positive(clearness_number, "clearness_number")?;
            }
            Self::AshraeTau { tau_b, tau_d } => {
                check_positive(tau_b, "tau_b")?;
                check_positive(tau_d, "tau_d")?;
            }
        }
        Ok(())
    }
}

/// Instantaneous solar angles in degrees (`°`) at a geographic location and solar hour.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolarPosition {
    /// Day of the year (`1..=365`).
    pub day_of_year: u16,
    /// Apparent solar time in hours (`0.0..=24.0`, where `12.0` is solar noon).
    pub solar_hour: f64,
    /// Solar declination in degrees (`-23.45..=23.45`, positive north).
    pub declination_deg: f64,
    /// Equation of time in minutes (`min`).
    pub equation_of_time_min: f64,
    /// Solar hour angle in degrees (`15 * (solar_hour - 12)`).
    pub hour_angle_deg: f64,
    /// Solar altitude above the horizon in degrees (`-90.0..=90.0`).
    pub altitude_deg: f64,
    /// Solar zenith angle in degrees (`0.0..=180.0`, `90.0 - altitude_deg`).
    pub zenith_deg: f64,
    /// Solar compass azimuth in degrees clockwise from North (`0` = N, `90` = E, `180` = S, `270` = W).
    pub azimuth_deg: f64,
}

/// Receiving surface tilt and compass orientation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SurfaceOrientation {
    /// Surface tilt from horizontal in degrees (`0.0` = horizontal upward, `90.0` = vertical, `180.0` = downward).
    pub tilt_deg: f64,
    /// Outward surface normal compass azimuth in degrees clockwise from North (`0.0..=360.0`).
    pub azimuth_deg: f64,
}

impl SurfaceOrientation {
    /// Creates and validates a tilted surface orientation.
    pub fn new(tilt_deg: f64, azimuth_deg: f64) -> Result<Self, MeprError> {
        let orient = Self {
            tilt_deg,
            azimuth_deg,
        };
        orient.validate()?;
        Ok(orient)
    }

    /// Creates a flat horizontal upward-facing orientation (`tilt_deg = 0.0`).
    #[must_use]
    pub const fn horizontal() -> Self {
        Self {
            tilt_deg: 0.0,
            azimuth_deg: 0.0,
        }
    }

    /// Creates a vertical wall orientation (`tilt_deg = 90.0`) facing `azimuth_deg`.
    pub fn vertical(azimuth_deg: f64) -> Result<Self, MeprError> {
        Self::new(90.0, azimuth_deg)
    }

    /// Validates surface tilt and azimuth bounds.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_range(self.tilt_deg, 0.0, 180.0, "tilt_deg")?;
        check_range(self.azimuth_deg, 0.0, 360.0, "azimuth_deg")?;
        Ok(())
    }
}

/// Clear-sky horizontal and tilted-surface solar irradiance components in `W/m^2`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SolarIrradiance {
    /// Direct normal irradiance (`E_DN`) in `W/m^2`.
    pub dni_w_m2: f64,
    /// Diffuse horizontal irradiance (`E_dH`) in `W/m^2`.
    pub dhi_w_m2: f64,
    /// Global horizontal irradiance (`E_tH = E_DN * sin(altitude) + E_dH`) in `W/m^2`.
    pub ghi_w_m2: f64,
    /// Direct beam irradiance incident on the tilted surface in `W/m^2`.
    pub beam_tilted_w_m2: f64,
    /// Sky diffuse irradiance incident on the tilted surface in `W/m^2`.
    pub diffuse_tilted_w_m2: f64,
    /// Ground-reflected irradiance incident on the tilted surface in `W/m^2`.
    pub ground_reflected_w_m2: f64,
    /// Total solar irradiance incident on the tilted surface in `W/m^2`.
    pub total_tilted_w_m2: f64,
    /// Angle of incidence between the sun vector and surface outward normal in degrees (`0.0..=180.0`).
    pub incidence_angle_deg: f64,
}

fn check_day_of_year(day_of_year: u16) -> Result<(), MeprError> {
    if !(1..=365).contains(&day_of_year) {
        return Err(MeprError::OutOfRange(format!(
            "day_of_year must be within 1..=365, got {day_of_year}"
        )));
    }
    Ok(())
}

/// Computes solar declination angle in degrees (`°`) using Cooper's ASHRAE equation.
pub fn solar_declination_deg(day_of_year: u16) -> Result<f64, MeprError> {
    check_day_of_year(day_of_year)?;
    let arg = 2.0 * PI * (284.0 + f64::from(day_of_year)) / DAYS_IN_YEAR;
    Ok(23.45 * arg.sin())
}

/// Computes the equation of time in minutes (`min`) using ASHRAE Fundamentals Chapter 14.
pub fn equation_of_time_min(day_of_year: u16) -> Result<f64, MeprError> {
    check_day_of_year(day_of_year)?;
    let gamma = 2.0 * PI * (f64::from(day_of_year) - 1.0) / DAYS_IN_YEAR;
    Ok(2.2918
        * (0.0075 + 0.1868 * gamma.cos()
            - 3.2077 * gamma.sin()
            - 1.4615 * (2.0 * gamma).cos()
            - 4.089 * (2.0 * gamma).sin()))
}

/// Converts local standard clock time (`0.0..=24.0` h) to apparent solar time (`0.0..24.0` h).
///
/// Uses geographic decimal longitude (`+` East, `-` West) and standard time-zone meridian
/// (`15 * UTC_offset_hours`, `+` East, `-` West).
pub fn apparent_solar_hour(
    local_standard_hour: f64,
    longitude_deg: f64,
    standard_meridian_deg: f64,
    day_of_year: u16,
) -> Result<f64, MeprError> {
    check_range(local_standard_hour, 0.0, 24.0, "local_standard_hour")?;
    check_range(longitude_deg, -180.0, 180.0, "longitude_deg")?;
    check_range(
        standard_meridian_deg,
        -180.0,
        180.0,
        "standard_meridian_deg",
    )?;
    let et_min = equation_of_time_min(day_of_year)?;
    let ast = local_standard_hour + et_min / 60.0 + (longitude_deg - standard_meridian_deg) / 15.0;
    Ok(ast.rem_euclid(24.0))
}

fn sun_enu_vector(latitude_deg: f64, declination_deg: f64, hour_angle_deg: f64) -> [f64; 3] {
    let phi = latitude_deg.to_radians();
    let delta = declination_deg.to_radians();
    let omega = hour_angle_deg.to_radians();

    let s_east = -delta.cos() * omega.sin();
    let s_north = phi.cos() * delta.sin() - phi.sin() * delta.cos() * omega.cos();
    let s_up = phi.cos() * delta.cos() * omega.cos() + phi.sin() * delta.sin();
    [s_east, s_north, s_up]
}

/// Computes ASHRAE solar position angles for given latitude, longitude, day of year (`1..=365`),
/// and apparent solar hour (`0.0..=24.0`).
pub fn solar_position(
    latitude_deg: f64,
    longitude_deg: f64,
    day_of_year: u16,
    solar_hour: f64,
) -> Result<SolarPosition, MeprError> {
    check_range(latitude_deg, -90.0, 90.0, "latitude_deg")?;
    check_range(longitude_deg, -180.0, 180.0, "longitude_deg")?;
    check_day_of_year(day_of_year)?;
    check_range(solar_hour, 0.0, 24.0, "solar_hour")?;

    let declination_deg = solar_declination_deg(day_of_year)?;
    let equation_of_time_min = equation_of_time_min(day_of_year)?;
    let hour_angle_deg = 15.0 * (solar_hour - 12.0);
    let [s_east, s_north, s_up] = sun_enu_vector(latitude_deg, declination_deg, hour_angle_deg);

    let altitude_deg = s_up.clamp(-1.0, 1.0).asin().to_degrees();
    let zenith_deg = 90.0 - altitude_deg;
    let horiz_proj = (s_east * s_east + s_north * s_north).sqrt();
    let azimuth_deg = if horiz_proj <= 1.0e-12 {
        0.0
    } else {
        s_east.atan2(s_north).to_degrees().rem_euclid(360.0)
    };

    Ok(SolarPosition {
        day_of_year,
        solar_hour,
        declination_deg,
        equation_of_time_min,
        hour_angle_deg,
        altitude_deg,
        zenith_deg,
        azimuth_deg,
    })
}

fn interpolate_ashrae_abc(day_of_year: u16) -> (f64, f64, f64) {
    let d = f64::from(day_of_year);
    for (idx, &(d0, a0, b0, c0)) in ASHRAE_ABC_TABLE.iter().enumerate() {
        let next = (idx + 1) % ASHRAE_ABC_TABLE.len();
        let (raw_d1, a1, b1, c1) = ASHRAE_ABC_TABLE[next];
        let d1 = if next == 0 {
            raw_d1 + DAYS_IN_YEAR
        } else {
            raw_d1
        };
        let d_wrapped = if idx == ASHRAE_ABC_TABLE.len() - 1 && d < d0 {
            d + DAYS_IN_YEAR
        } else {
            d
        };
        if d_wrapped >= d0 && d_wrapped <= d1 {
            let t = (d_wrapped - d0) / (d1 - d0);
            return (a0 + t * (a1 - a0), b0 + t * (b1 - b0), c0 + t * (c1 - c0));
        }
    }
    (
        ASHRAE_ABC_TABLE[0].1,
        ASHRAE_ABC_TABLE[0].2,
        ASHRAE_ABC_TABLE[0].3,
    )
}

fn beam_and_diffuse_horizontal(
    day_of_year: u16,
    altitude_deg: f64,
    sin_alt: f64,
    model: &ClearSkyModel,
) -> (f64, f64) {
    if sin_alt <= 0.0 {
        return (0.0, 0.0);
    }

    match *model {
        ClearSkyModel::AshraeAbc { clearness_number } => {
            let (a, b, c) = interpolate_ashrae_abc(day_of_year);
            let dni = clearness_number * a * (-b / sin_alt).exp();
            let dhi = c * dni;
            (dni, dhi)
        }
        ClearSkyModel::AshraeTau { tau_b, tau_d } => {
            let e0 = SOLAR_CONSTANT_W_M2
                * (1.0 + 0.033 * (2.0 * PI * (f64::from(day_of_year) - 3.0) / DAYS_IN_YEAR).cos());
            let air_mass_denom =
                sin_alt + 0.50572 * (6.07995 + altitude_deg.max(0.0)).powf(-1.6364);
            let air_mass = 1.0 / air_mass_denom;
            let ab = 1.454 - 0.406 * tau_b - 0.268 * tau_d + 0.021 * tau_b * tau_d;
            let ad = 0.507 + 0.205 * tau_b - 0.080 * tau_d - 0.190 * tau_b * tau_d;
            let dni = e0 * (-tau_b * air_mass.powf(ab)).exp();
            let dhi = e0 * (-tau_d * air_mass.powf(ad)).exp();
            (dni, dhi)
        }
    }
}

/// Computes ASHRAE clear-sky direct, diffuse, ground-reflected, and total solar irradiance (`W/m^2`)
/// incident on an arbitrarily tilted and oriented surface.
pub fn clear_sky_irradiance(
    latitude_deg: f64,
    longitude_deg: f64,
    day_of_year: u16,
    solar_hour: f64,
    surface: SurfaceOrientation,
    ground_reflectance: f64,
    model: &ClearSkyModel,
) -> Result<SolarIrradiance, MeprError> {
    surface.validate()?;
    check_unit_interval(ground_reflectance, "ground_reflectance")?;
    model.validate()?;

    let pos = solar_position(latitude_deg, longitude_deg, day_of_year, solar_hour)?;
    let sun = sun_enu_vector(latitude_deg, pos.declination_deg, pos.hour_angle_deg);

    let tilt = surface.tilt_deg.to_radians();
    let surf_az = surface.azimuth_deg.to_radians();
    let normal = [
        tilt.sin() * surf_az.sin(),
        tilt.sin() * surf_az.cos(),
        tilt.cos(),
    ];

    let cos_theta = (sun[0] * normal[0] + sun[1] * normal[1] + sun[2] * normal[2]).clamp(-1.0, 1.0);
    let incidence_angle_deg = cos_theta.acos().to_degrees();
    let sin_alt = sun[2];

    if sin_alt <= 0.0 {
        return Ok(SolarIrradiance {
            dni_w_m2: 0.0,
            dhi_w_m2: 0.0,
            ghi_w_m2: 0.0,
            beam_tilted_w_m2: 0.0,
            diffuse_tilted_w_m2: 0.0,
            ground_reflected_w_m2: 0.0,
            total_tilted_w_m2: 0.0,
            incidence_angle_deg,
        });
    }

    let (dni_w_m2, dhi_w_m2) =
        beam_and_diffuse_horizontal(day_of_year, pos.altitude_deg, sin_alt, model);
    let ghi_w_m2 = dni_w_m2 * sin_alt + dhi_w_m2;
    let beam_tilted_w_m2 = dni_w_m2 * cos_theta.max(0.0);

    // ASHRAE Fundamentals Ch. 14 anisotropic sky diffuse factor
    let y = (0.55 + 0.437 * cos_theta + 0.313 * cos_theta * cos_theta).max(0.45);
    let diffuse_tilted_w_m2 = if surface.tilt_deg <= 90.0 {
        dhi_w_m2 * (y * tilt.sin() + tilt.cos())
    } else {
        dhi_w_m2 * (y * tilt.sin())
    };

    let ground_reflected_w_m2 = ghi_w_m2 * ground_reflectance * 0.5 * (1.0 - tilt.cos());
    let total_tilted_w_m2 = beam_tilted_w_m2 + diffuse_tilted_w_m2 + ground_reflected_w_m2;
    check_finite(total_tilted_w_m2, "total_tilted_w_m2")?;

    Ok(SolarIrradiance {
        dni_w_m2,
        dhi_w_m2,
        ghi_w_m2,
        beam_tilted_w_m2,
        diffuse_tilted_w_m2,
        ground_reflected_w_m2,
        total_tilted_w_m2,
        incidence_angle_deg,
    })
}

/// Computes 24 hourly clear-sky irradiances (`solar_hour = 0.0..=23.0`) on a surface.
pub fn hourly_clear_sky_irradiance(
    latitude_deg: f64,
    longitude_deg: f64,
    day_of_year: u16,
    surface: SurfaceOrientation,
    ground_reflectance: f64,
    model: &ClearSkyModel,
) -> Result<[SolarIrradiance; 24], MeprError> {
    let zero = SolarIrradiance {
        dni_w_m2: 0.0,
        dhi_w_m2: 0.0,
        ghi_w_m2: 0.0,
        beam_tilted_w_m2: 0.0,
        diffuse_tilted_w_m2: 0.0,
        ground_reflected_w_m2: 0.0,
        total_tilted_w_m2: 0.0,
        incidence_angle_deg: 90.0,
    };
    let mut out = [zero; 24];
    for (hour, slot) in out.iter_mut().enumerate() {
        *slot = clear_sky_irradiance(
            latitude_deg,
            longitude_deg,
            day_of_year,
            hour as f64,
            surface,
            ground_reflectance,
            model,
        )?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{
        ClearSkyModel, SurfaceOrientation, apparent_solar_hour, clear_sky_irradiance,
        equation_of_time_min, hourly_clear_sky_irradiance, solar_declination_deg, solar_position,
    };
    use mepr_core::MeprError;

    #[test]
    fn equinox_equator_solar_noon_altitude_is_90_deg_and_night_irradiance_is_zero()
    -> Result<(), Box<dyn std::error::Error>> {
        // March 21 (day 80) at equator solar noon (12:00)
        let pos_day80 = solar_position(0.0, 0.0, 80, 12.0)?;
        assert!((pos_day80.altitude_deg - 90.0).abs() < 0.5);

        // Day 81 is exact zero-declination crossing in Cooper's equation
        let pos_day81 = solar_position(0.0, 0.0, 81, 12.0)?;
        assert!((pos_day81.altitude_deg - 90.0).abs() < 0.05);

        // Midnight irradiance must be strictly zero across all components
        let model = ClearSkyModel::default();
        let roof = SurfaceOrientation::horizontal();
        let night = clear_sky_irradiance(45.0, -75.0, 172, 0.0, roof, 0.2, &model)?;
        assert_eq!(night.dni_w_m2, 0.0);
        assert_eq!(night.dhi_w_m2, 0.0);
        assert_eq!(night.ghi_w_m2, 0.0);
        assert_eq!(night.beam_tilted_w_m2, 0.0);
        assert_eq!(night.diffuse_tilted_w_m2, 0.0);
        assert_eq!(night.ground_reflected_w_m2, 0.0);
        assert_eq!(night.total_tilted_w_m2, 0.0);

        // Horizontal roof at noon should have GHI == total_tilted_w_m2 and zero ground reflection
        let noon_roof = clear_sky_irradiance(0.0, 0.0, 81, 12.0, roof, 0.2, &model)?;
        assert!((noon_roof.total_tilted_w_m2 - noon_roof.ghi_w_m2).abs() < 1.0e-9);
        assert_eq!(noon_roof.ground_reflected_w_m2, 0.0);
        assert!(noon_roof.dni_w_m2 > 900.0);
        assert!(noon_roof.incidence_angle_deg < 0.1);
        Ok(())
    }

    #[test]
    fn solar_azimuth_orientation_and_tau_model_checks() -> Result<(), Box<dyn std::error::Error>> {
        // Mid-northern hemisphere (40 N) on June 21 (day 172):
        // Sunrise East (~65-90 deg), solar noon due South (180 deg), afternoon West (~270 deg)
        let noon = solar_position(40.0, 0.0, 172, 12.0)?;
        assert!((noon.azimuth_deg - 180.0).abs() < 1.0e-9);
        assert!((solar_declination_deg(172)? - 23.45).abs() < 0.1);
        assert!(equation_of_time_min(172)?.abs() < 5.0);

        let morning = solar_position(40.0, 0.0, 172, 9.0)?;
        assert!(morning.azimuth_deg > 70.0 && morning.azimuth_deg < 130.0);

        let afternoon = solar_position(40.0, 0.0, 172, 15.0)?;
        assert!(afternoon.azimuth_deg > 230.0 && afternoon.azimuth_deg < 290.0);

        // East wall receives higher irradiance in the morning than in the afternoon
        let model = ClearSkyModel::default();
        let east_wall = SurfaceOrientation::vertical(90.0)?;
        let east_hourly = hourly_clear_sky_irradiance(40.0, 0.0, 172, east_wall, 0.2, &model)?;
        assert!(east_hourly[9].total_tilted_w_m2 > east_hourly[15].total_tilted_w_m2);

        // ASHRAE Tau model sanity check
        let tau_model = ClearSkyModel::AshraeTau {
            tau_b: 0.35,
            tau_d: 2.35,
        };
        let tau_noon = clear_sky_irradiance(40.0, 0.0, 172, 12.0, east_wall, 0.2, &tau_model)?;
        assert!(tau_noon.dni_w_m2 > 700.0 && tau_noon.dni_w_m2 < 1200.0);
        assert!(tau_noon.dhi_w_m2 > 50.0 && tau_noon.dhi_w_m2 < 250.0);

        // Southern hemisphere equinox noon points due North (0 deg)
        let south_noon = solar_position(-35.0, 0.0, 81, 12.0)?;
        assert!(south_noon.azimuth_deg < 1.0e-9 || (south_noon.azimuth_deg - 360.0).abs() < 1.0e-9);

        // Year-end wrap interpolation (Dec 31 and Jan 1) produces valid clear-sky DNI
        let dec31 = clear_sky_irradiance(25.0, 0.0, 365, 12.0, east_wall, 0.2, &model)?;
        let jan1 = clear_sky_irradiance(25.0, 0.0, 1, 12.0, east_wall, 0.2, &model)?;
        assert!((dec31.dni_w_m2 - jan1.dni_w_m2).abs() < 10.0);
        assert!((dec31.ground_reflected_w_m2 - 0.5 * 0.2 * dec31.ghi_w_m2).abs() < 1.0e-9);

        // Local standard time conversion sanity check
        let ast = apparent_solar_hour(12.0, 103.8, 120.0, 80)?;
        assert!(ast > 10.5 && ast < 11.2);
        Ok(())
    }

    #[test]
    fn solar_rejects_invalid_inputs() {
        assert!(matches!(
            solar_position(91.0, 0.0, 80, 12.0),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            solar_position(0.0, 181.0, 80, 12.0),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            solar_position(0.0, 0.0, 0, 12.0),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            solar_position(0.0, 0.0, 366, 12.0),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            solar_position(0.0, 0.0, 80, 24.5),
            Err(MeprError::OutOfRange(_))
        ));
    }
}
