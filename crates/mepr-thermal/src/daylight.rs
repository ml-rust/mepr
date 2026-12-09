//! Perez-sky annual daylight autonomy (`sDA 300/50%`) and Annual Sunlight Exposure (`ASE 1000,250`)
//! evaluator following IES LM-83 and Perez et al. (1990) luminous efficacy correlations.

use std::f64::consts::PI;

use mepr_core::{HourlyWeatherRecord, MeprError, WeatherYear, dew_point_c};
use serde::{Deserialize, Serialize};

use crate::envelope::{GlazingKind, ZoneEnvelope};
use crate::solar::{apparent_solar_hour, solar_position};
use crate::validate::{check_finite, check_positive, check_range, check_unit_interval};

const SOLAR_CONSTANT_W_M2: f64 = 1367.0;
const DAYS_BEFORE_MONTH: [u16; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];

/// Perez et al. (1990) sky clearness bin upper thresholds.
const PEREZ_EPSILON_BINS: [f64; 7] = [1.065, 1.230, 1.500, 1.950, 2.800, 4.500, 6.200];

/// Perez et al. (1990) Table 4 diffuse horizontal luminous efficacy coefficients `(a, b, c, d)`.
const PEREZ_DIFFUSE_COEFFS: [(f64, f64, f64, f64); 8] = [
    (97.24, -0.46, 12.00, -8.91),
    (107.22, 1.15, 0.59, -3.95),
    (104.97, 2.96, -5.53, -8.77),
    (102.39, 5.59, -13.95, -13.90),
    (100.71, 5.94, -22.75, -23.74),
    (106.42, 3.83, -36.15, -28.83),
    (141.88, 1.90, -53.24, -14.03),
    (152.23, 0.35, -45.27, -7.98),
];

/// Perez et al. (1990) Table 4 direct normal luminous efficacy coefficients `(a, b, c, d)`.
const PEREZ_DIRECT_COEFFS: [(f64, f64, f64, f64); 8] = [
    (57.20, -4.55, -2.98, 117.12),
    (98.99, -3.46, -1.21, 12.38),
    (109.83, -4.90, -1.71, -8.81),
    (110.34, -5.84, -1.99, -4.56),
    (106.36, -3.97, -1.75, -6.16),
    (107.19, -1.25, -1.51, -26.73),
    (105.75, 0.77, -1.26, -34.44),
    (101.18, 1.58, -1.10, -8.29),
];

/// 3-point Gauss-Legendre nodes and weights on `[-1, 1]` for aperture sky-factor integration.
const GL3_NODES: [f64; 3] = [-0.774_596_669_241_483_4, 0.0, 0.774_596_669_241_483_4];
const GL3_WEIGHTS: [f64; 3] = [
    0.555_555_555_555_555_6,
    0.888_888_888_888_888_8,
    0.555_555_555_555_555_6,
];

/// Horizontal workplane daylight sensor coordinate in room-local Cartesian meters.
///
/// Room coordinate axes:
/// - `x_m` in `[0, room_dims_m[0]]`: West (`0`) to East (`W`)
/// - `y_m` in `[0, room_dims_m[1]]`: South (`0`) to North (`D`)
/// - `z_m` in `[0, room_dims_m[2]]`: Floor (`0`) to Ceiling (`H`)
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DaylightSensorPoint {
    /// Distance from the West wall along the East axis in meters (`m`).
    pub x_m: f64,
    /// Distance from the South wall along the North axis in meters (`m`).
    pub y_m: f64,
    /// Workplane elevation above the finished floor in meters (`m`).
    pub z_m: f64,
}

/// Configuration for IES LM-83 Spatial Daylight Autonomy (`sDA`) and Annual Sunlight Exposure (`ASE`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DaylightConfig {
    /// First occupied hour of day inclusive (`1..=24`, LM-83 default `8`).
    pub occupied_start_hour: u8,
    /// Last occupied hour of day inclusive (`1..=24`, LM-83 default `18`).
    pub occupied_end_hour: u8,
    /// Target workplane illuminance threshold for `sDA` in lux (LM-83 default `300.0`).
    pub sda_illuminance_lux: f64,
    /// Minimum fraction of occupied hours meeting `sda_illuminance_lux` (`0.0..=1.0`, default `0.50`).
    pub sda_time_fraction: f64,
    /// Direct-sun workplane illuminance threshold for `ASE` in lux (LM-83 default `1000.0`).
    pub ase_direct_lux: f64,
    /// Maximum allowable annual occupied hours exceeding `ase_direct_lux` (LM-83 default `250`).
    pub ase_hours_limit: usize,
    /// Exterior ground solar/visible reflectance in `0.0..=1.0` (default `0.20`).
    pub ground_reflectance: f64,
    /// Area-weighted mean interior room surface reflectance in `0.0..1.0` (default `0.50`).
    pub interior_reflectance: f64,
}

impl Default for DaylightConfig {
    fn default() -> Self {
        Self {
            occupied_start_hour: 8,
            occupied_end_hour: 18,
            sda_illuminance_lux: 300.0,
            sda_time_fraction: 0.50,
            ase_direct_lux: 1000.0,
            ase_hours_limit: 250,
            ground_reflectance: 0.20,
            interior_reflectance: 0.50,
        }
    }
}

impl DaylightConfig {
    /// Validates occupied schedule bounds, illuminance thresholds, and surface reflectances.
    pub fn validate(&self) -> Result<(), MeprError> {
        if !(1..=24).contains(&self.occupied_start_hour)
            || !(1..=24).contains(&self.occupied_end_hour)
            || self.occupied_start_hour > self.occupied_end_hour
        {
            return Err(MeprError::OutOfRange(format!(
                "occupied hours must satisfy 1 <= start ({}) <= end ({}) <= 24",
                self.occupied_start_hour, self.occupied_end_hour
            )));
        }
        check_positive(self.sda_illuminance_lux, "sda_illuminance_lux")?;
        check_unit_interval(self.sda_time_fraction, "sda_time_fraction")?;
        check_positive(self.ase_direct_lux, "ase_direct_lux")?;
        check_unit_interval(self.ground_reflectance, "ground_reflectance")?;
        check_range(self.interior_reflectance, 0.0, 0.98, "interior_reflectance")?;
        Ok(())
    }
}

/// Annual daylight autonomy summary across the sensor grid.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DaylightAutonomyResult {
    /// Spatial Daylight Autonomy: percentage of sensors meeting `sda_illuminance_lux` for at least
    /// `sda_time_fraction` of occupied hours (`0.0..=100.0`).
    pub sda_percent: f64,
    /// Annual Sunlight Exposure: percentage of sensors exceeding `ase_direct_lux` of direct sun
    /// for more than `ase_hours_limit` occupied hours (`0.0..=100.0`).
    pub ase_percent: f64,
    /// Mean Daylight Autonomy across all sensors (`0.0..=100.0`).
    pub mean_daylight_autonomy_pct: f64,
    /// Number of workplane sensor points evaluated.
    pub sensor_count: usize,
    /// Total number of occupied hours evaluated across the year.
    pub occupied_hours: usize,
}

#[derive(Debug, Clone, Copy)]
struct Aperture {
    center: [f64; 3],
    u_axis: [f64; 3],
    v_axis: [f64; 3],
    normal_out: [f64; 3],
    half_u: f64,
    half_v: f64,
    area_m2: f64,
    vlt: f64,
    tilt_deg: f64,
    is_skylight: bool,
}

fn build_apertures(envelope: &ZoneEnvelope, room_dims_m: [f64; 3]) -> Vec<Aperture> {
    let [w, d, h] = room_dims_m;
    let mut apertures = Vec::with_capacity(envelope.glazing.len());

    for g in &envelope.glazing {
        let vlt = (g.assembly.visible_transmittance * g.external_shading_factor).clamp(0.0, 1.0);
        if vlt <= 0.0 {
            continue;
        }

        if g.kind == GlazingKind::Skylight || g.tilt_deg < 45.0 {
            let side = g.area_m2.sqrt();
            let width_x = side.min(w);
            let depth_y = (g.area_m2 / width_x).min(d);
            apertures.push(Aperture {
                center: [0.5 * w, 0.5 * d, h],
                u_axis: [1.0, 0.0, 0.0],
                v_axis: [0.0, 1.0, 0.0],
                normal_out: [0.0, 0.0, 1.0],
                half_u: 0.5 * width_x,
                half_v: 0.5 * depth_y,
                area_m2: width_x * depth_y,
                vlt,
                tilt_deg: g.tilt_deg,
                is_skylight: true,
            });
            continue;
        }

        let az = g.azimuth_deg.rem_euclid(360.0);
        let (wall_span, center_xy, u_axis, normal_out) = if (135.0..225.0).contains(&az) {
            // South wall at y = 0
            (w, [0.5 * w, 0.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0])
        } else if (45.0..135.0).contains(&az) {
            // East wall at x = W
            (d, [w, 0.5 * d], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0])
        } else if (225.0..315.0).contains(&az) {
            // West wall at x = 0
            (d, [0.0, 0.5 * d], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0])
        } else {
            // North wall at y = D
            (w, [0.5 * w, d], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
        };

        let win_h = (g.area_m2 / (0.8 * wall_span))
            .clamp(0.4 * h, 0.65 * h)
            .min(h * 0.9);
        let win_w = (g.area_m2 / win_h).min(wall_span);
        let win_h_actual = (g.area_m2 / win_w).min(h * 0.9);
        // Place sill near 0.30 * H and head near min(0.95 * H, sill + win_h_actual)
        let sill = (0.30 * h).min(h - win_h_actual);
        let center_z = sill + 0.5 * win_h_actual;

        apertures.push(Aperture {
            center: [center_xy[0], center_xy[1], center_z],
            u_axis,
            v_axis: [0.0, 0.0, 1.0],
            normal_out,
            half_u: 0.5 * win_w,
            half_v: 0.5 * win_h_actual,
            area_m2: win_w * win_h_actual,
            vlt,
            tilt_deg: g.tilt_deg,
            is_skylight: false,
        });
    }

    apertures
}

fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Computes the diffuse configuration factor `F_{sensor -> aperture}` from an upward-facing
/// horizontal sensor point to an aperture rectangle using 3x3 Gauss-Legendre quadrature.
fn sensor_aperture_config_factor(sensor: [f64; 3], ap: &Aperture) -> f64 {
    let mut integral = 0.0;
    let jacobian = ap.half_u * ap.half_v;

    for (iu, &xi) in GL3_NODES.iter().enumerate() {
        let wu = GL3_WEIGHTS[iu];
        let u = xi * ap.half_u;
        for (iv, &eta) in GL3_NODES.iter().enumerate() {
            let wv = GL3_WEIGHTS[iv];
            let v = eta * ap.half_v;

            let pt = [
                ap.center[0] + u * ap.u_axis[0] + v * ap.v_axis[0],
                ap.center[1] + u * ap.u_axis[1] + v * ap.v_axis[1],
                ap.center[2] + u * ap.u_axis[2] + v * ap.v_axis[2],
            ];
            let dvec = sub3(pt, sensor);
            let r2 = dot3(dvec, dvec);
            if r2 <= 1.0e-8 {
                continue;
            }
            let r = r2.sqrt();
            // Upward horizontal sensor normal is (0, 0, 1)
            let cos_s = dvec[2] / r;
            // Inward-facing aperture normal is -ap.normal_out; vector from aperture to sensor is -dvec
            let cos_a = dot3(dvec, ap.normal_out) / r;
            if cos_s > 0.0 && cos_a > 0.0 {
                integral += wu * wv * (cos_s * cos_a) / (PI * r2);
            }
        }
    }

    (integral * jacobian).clamp(0.0, 1.0)
}

/// Checks whether a direct solar ray from `sensor` along unit sun vector `sun_enu` passes through
/// the rectangular aperture `ap`.
fn ray_hits_aperture(sensor: [f64; 3], sun_enu: [f64; 3], ap: &Aperture) -> bool {
    let denom = dot3(sun_enu, ap.normal_out);
    if denom <= 1.0e-6 {
        return false;
    }
    let t = dot3(sub3(ap.center, sensor), ap.normal_out) / denom;
    if t <= 0.0 {
        return false;
    }
    let hit = [
        sensor[0] + t * sun_enu[0],
        sensor[1] + t * sun_enu[1],
        sensor[2] + t * sun_enu[2],
    ];
    let rel = sub3(hit, ap.center);
    let u = dot3(rel, ap.u_axis);
    let v = dot3(rel, ap.v_axis);
    u.abs() <= ap.half_u && v.abs() <= ap.half_v
}

/// Computes Perez et al. (1990) diffuse horizontal (`E_dh_lux`) and direct normal (`E_dn_lux`)
/// illuminances in lux from hourly weather irradiance and solar zenith angle.
fn perez_illuminance_lux(
    rec: &HourlyWeatherRecord,
    day_of_year: u16,
    zenith_deg: f64,
) -> (f64, f64) {
    let z_rad = zenith_deg.clamp(0.0, 89.5).to_radians();
    let cos_z = z_rad.cos().max(0.01);

    let dhi = rec.dhi_w_m2.max(0.0);
    let dni = rec.dni_w_m2.max(0.0);
    if dhi <= 1.0e-3 && dni <= 1.0e-3 {
        return (0.0, 0.0);
    }

    let kappa_z3 = 1.041 * z_rad * z_rad * z_rad;
    let epsilon = if dhi > 1.0 {
        ((dhi + dni) / dhi + kappa_z3) / (1.0 + kappa_z3)
    } else {
        8.0
    };

    let mut bin = PEREZ_EPSILON_BINS.len();
    for (idx, &thresh) in PEREZ_EPSILON_BINS.iter().enumerate() {
        if epsilon < thresh {
            bin = idx;
            break;
        }
    }

    let air_mass = 1.0 / (cos_z + 0.15 * (93.885 - zenith_deg.min(89.5)).powf(-1.253));
    let e0 = SOLAR_CONSTANT_W_M2
        * (1.0 + 0.033 * (2.0 * PI * (f64::from(day_of_year) - 3.0) / 365.0).cos());
    let delta = (dhi * air_mass / e0).clamp(0.01, 1.5);

    // Atmospheric precipitable water content W (cm) from dew-point temperature
    let rh_frac = (rec.rel_humidity_pct / 100.0).clamp(0.05, 1.0);
    let t_dp =
        dew_point_c(rec.dry_bulb_c, rh_frac, rec.pressure_pa).unwrap_or(rec.dry_bulb_c - 8.0);
    let w_cm = (0.07 * t_dp - 0.075).exp().clamp(0.2, 6.0);

    let (ad, bd, cd, dd) = PEREZ_DIFFUSE_COEFFS[bin];
    let k_diffuse = (ad + bd * w_cm + cd * cos_z + dd * delta.ln()).clamp(60.0, 160.0);

    let (ab, bb, cb, db) = PEREZ_DIRECT_COEFFS[bin];
    let k_direct =
        (ab + bb * w_cm + cb * (5.73 * z_rad - 5.0).exp() + db * delta).clamp(40.0, 130.0);

    (dhi * k_diffuse, dni * k_direct)
}

fn day_of_year_from_record(rec: &HourlyWeatherRecord) -> u16 {
    let m_idx = usize::from(rec.month.saturating_sub(1)).min(11);
    (DAYS_BEFORE_MONTH[m_idx] + u16::from(rec.day)).clamp(1, 365)
}

/// Evaluates annual Perez-sky Spatial Daylight Autonomy (`sDA`) and Annual Sunlight Exposure (`ASE`)
/// over an 8760-hour [`WeatherYear`] for a rectangular room envelope and sensor grid.
///
/// Combines Perez (1990) sky luminous efficacy, [`solar_position`] geometry, direct-sun
/// ray-aperture intersection testing (`ASE`), 3x3 Gauss-Legendre sky configuration factors, and
/// BRE split-flux interior inter-reflection (`sDA`).
pub fn evaluate_daylight_autonomy(
    envelope: &ZoneEnvelope,
    room_dims_m: [f64; 3],
    sensors: &[DaylightSensorPoint],
    weather: &WeatherYear,
    config: &DaylightConfig,
) -> Result<DaylightAutonomyResult, MeprError> {
    envelope.validate()?;
    weather.validate()?;
    config.validate()?;

    check_positive(room_dims_m[0], "room_dims_m[0]")?;
    check_positive(room_dims_m[1], "room_dims_m[1]")?;
    check_positive(room_dims_m[2], "room_dims_m[2]")?;

    if sensors.is_empty() {
        return Err(MeprError::InvalidParameter(
            "sensors must contain at least one DaylightSensorPoint".to_string(),
        ));
    }

    for (idx, s) in sensors.iter().enumerate() {
        check_finite(s.x_m, &format!("sensors[{idx}].x_m"))?;
        check_finite(s.y_m, &format!("sensors[{idx}].y_m"))?;
        check_finite(s.z_m, &format!("sensors[{idx}].z_m"))?;
        check_range(s.x_m, 0.0, room_dims_m[0], &format!("sensors[{idx}].x_m"))?;
        check_range(s.y_m, 0.0, room_dims_m[1], &format!("sensors[{idx}].y_m"))?;
        check_range(s.z_m, 0.0, room_dims_m[2], &format!("sensors[{idx}].z_m"))?;
    }

    let apertures = build_apertures(envelope, room_dims_m);
    let room_surface_area = 2.0
        * (room_dims_m[0] * room_dims_m[1]
            + room_dims_m[0] * room_dims_m[2]
            + room_dims_m[1] * room_dims_m[2]);

    // Precompute sensor-to-aperture diffuse sky configuration factors
    let mut config_factors = vec![vec![0.0_f64; apertures.len()]; sensors.len()];
    for (s_idx, s) in sensors.iter().enumerate() {
        let pt = [s.x_m, s.y_m, s.z_m];
        for (a_idx, ap) in apertures.iter().enumerate() {
            config_factors[s_idx][a_idx] = sensor_aperture_config_factor(pt, ap);
        }
    }

    let mut sda_hours = vec![0_usize; sensors.len()];
    let mut ase_hours = vec![0_usize; sensors.len()];
    let mut occupied_hours = 0_usize;

    let std_meridian = (weather.site.timezone_hours * 15.0).clamp(-180.0, 180.0);

    for rec in &weather.records {
        if rec.hour < config.occupied_start_hour || rec.hour > config.occupied_end_hour {
            continue;
        }
        occupied_hours += 1;

        if apertures.is_empty()
            || (rec.ghi_w_m2 <= 0.0 && rec.dni_w_m2 <= 0.0 && rec.dhi_w_m2 <= 0.0)
        {
            continue;
        }

        let doy = day_of_year_from_record(rec);
        let local_hour = (f64::from(rec.hour) - 0.5).clamp(0.0, 24.0);
        let ast = apparent_solar_hour(local_hour, weather.site.longitude_deg, std_meridian, doy)?;
        let pos = solar_position(
            weather.site.latitude_deg,
            weather.site.longitude_deg,
            doy,
            ast,
        )?;
        if pos.altitude_deg <= 0.0 {
            continue;
        }

        let alt = pos.altitude_deg.to_radians();
        let az = pos.azimuth_deg.to_radians();
        let sun_enu = [alt.cos() * az.sin(), alt.cos() * az.cos(), alt.sin()];
        let sin_alt = sun_enu[2];

        let (e_dh_lux, e_dn_lux) = perez_illuminance_lux(rec, doy, pos.zenith_deg);
        let e_gh_lux = e_dh_lux + e_dn_lux * sin_alt;

        // Per-aperture exterior diffuse illuminance and entering luminous flux for split-flux IRC
        let mut ap_diff_lux = vec![0.0_f64; apertures.len()];
        let mut total_flux_lm = 0.0_f64;

        for (a_idx, ap) in apertures.iter().enumerate() {
            let cos_inc = dot3(sun_enu, ap.normal_out).max(0.0);
            let tilt_rad = ap.tilt_deg.to_radians();
            let sky_view = 0.5 * (1.0 + tilt_rad.cos());
            let ground_view = 0.5 * (1.0 - tilt_rad.cos());
            let e_diff_facade =
                e_dh_lux * sky_view + e_gh_lux * config.ground_reflectance * ground_view;
            ap_diff_lux[a_idx] = e_diff_facade;

            let e_beam_facade = e_dn_lux * cos_inc;
            total_flux_lm += ap.area_m2 * ap.vlt * (e_diff_facade + e_beam_facade);
        }

        // BRE split-flux internally reflected illuminance (`lux`)
        let e_irc_lux = (total_flux_lm * config.interior_reflectance)
            / (room_surface_area * (1.0 - config.interior_reflectance));

        for (s_idx, s) in sensors.iter().enumerate() {
            let pt = [s.x_m, s.y_m, s.z_m];
            let mut e_direct_lux = 0.0_f64;
            let mut e_sky_lux = 0.0_f64;

            for (a_idx, ap) in apertures.iter().enumerate() {
                if e_dn_lux > 0.0 && ray_hits_aperture(pt, sun_enu, ap) {
                    e_direct_lux += e_dn_lux * sin_alt * ap.vlt;
                }
                let e_aperture_diff = if ap.is_skylight {
                    e_dh_lux
                } else {
                    ap_diff_lux[a_idx]
                };
                e_sky_lux += e_aperture_diff * config_factors[s_idx][a_idx] * ap.vlt;
            }

            if e_direct_lux >= config.ase_direct_lux {
                ase_hours[s_idx] += 1;
            }
            if (e_direct_lux + e_sky_lux + e_irc_lux) >= config.sda_illuminance_lux {
                sda_hours[s_idx] += 1;
            }
        }
    }

    let sensor_count = sensors.len();
    let occ_f = occupied_hours.max(1) as f64;
    let mut sda_passing = 0_usize;
    let mut ase_exceeding = 0_usize;
    let mut da_sum = 0.0_f64;

    for s_idx in 0..sensor_count {
        let da_frac = sda_hours[s_idx] as f64 / occ_f;
        da_sum += da_frac;
        if da_frac >= config.sda_time_fraction {
            sda_passing += 1;
        }
        if ase_hours[s_idx] > config.ase_hours_limit {
            ase_exceeding += 1;
        }
    }

    Ok(DaylightAutonomyResult {
        sda_percent: 100.0 * (sda_passing as f64 / sensor_count as f64),
        ase_percent: 100.0 * (ase_exceeding as f64 / sensor_count as f64),
        mean_daylight_autonomy_pct: 100.0 * (da_sum / sensor_count as f64),
        sensor_count,
        occupied_hours,
    })
}

#[cfg(test)]
mod tests {
    use mepr_core::{MeprError, synthetic_bestest_denver_weather};

    use super::{DaylightConfig, DaylightSensorPoint, evaluate_daylight_autonomy};
    use crate::envelope::{GlazingAssembly, GlazingElement, ZoneEnvelope};

    #[test]
    fn south_glazed_room_near_vs_deep_and_zero_glazing() -> Result<(), MeprError> {
        let weather = synthetic_bestest_denver_weather();
        let config = DaylightConfig::default();
        let room_dims = [8.0, 10.0, 3.0];

        // South-facing clear glazing on y = 0
        let glazing = GlazingAssembly::from_shgc("clear_double", 2.8, 0.70, 0.65)?;
        let south_window = GlazingElement::window("south_win", glazing, 4.5, 180.0)?;
        let glazed_env = ZoneEnvelope {
            glazing: vec![south_window],
            ..ZoneEnvelope::new()
        };

        let near_sensors = [
            DaylightSensorPoint {
                x_m: 3.5,
                y_m: 0.9,
                z_m: 0.8,
            },
            DaylightSensorPoint {
                x_m: 4.0,
                y_m: 0.9,
                z_m: 0.8,
            },
            DaylightSensorPoint {
                x_m: 4.5,
                y_m: 0.9,
                z_m: 0.8,
            },
        ];
        let deep_sensors = [
            DaylightSensorPoint {
                x_m: 3.5,
                y_m: 9.2,
                z_m: 0.8,
            },
            DaylightSensorPoint {
                x_m: 4.0,
                y_m: 9.2,
                z_m: 0.8,
            },
            DaylightSensorPoint {
                x_m: 4.5,
                y_m: 9.2,
                z_m: 0.8,
            },
        ];

        let near_res =
            evaluate_daylight_autonomy(&glazed_env, room_dims, &near_sensors, &weather, &config)?;
        let deep_res =
            evaluate_daylight_autonomy(&glazed_env, room_dims, &deep_sensors, &weather, &config)?;

        assert_eq!(near_res.occupied_hours, 365 * 11);
        assert_eq!(near_res.sensor_count, 3);
        assert!(
            near_res.mean_daylight_autonomy_pct > deep_res.mean_daylight_autonomy_pct,
            "near-window DA ({:.1}%) must exceed deep-interior DA ({:.1}%)",
            near_res.mean_daylight_autonomy_pct,
            deep_res.mean_daylight_autonomy_pct
        );
        assert!(
            near_res.sda_percent >= deep_res.sda_percent && near_res.sda_percent > 50.0,
            "near-window sDA ({:.1}%) must be > 50% and >= deep sDA ({:.1}%)",
            near_res.sda_percent,
            deep_res.sda_percent
        );
        assert!(
            near_res.ase_percent > deep_res.ase_percent,
            "near-window ASE ({:.1}%) must exceed deep-interior ASE ({:.1}%)",
            near_res.ase_percent,
            deep_res.ase_percent
        );

        // Zero-glazing room must yield exactly 0% sDA and 0% ASE
        let opaque_env = ZoneEnvelope::new();
        let opaque_res =
            evaluate_daylight_autonomy(&opaque_env, room_dims, &near_sensors, &weather, &config)?;
        assert_eq!(opaque_res.sda_percent, 0.0);
        assert_eq!(opaque_res.ase_percent, 0.0);
        assert_eq!(opaque_res.mean_daylight_autonomy_pct, 0.0);

        Ok(())
    }
}
