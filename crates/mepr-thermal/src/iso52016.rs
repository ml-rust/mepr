//! ISO 52016-1:2017 multi-node RC hourly building energy simulation solver.
//!
//! Discretizes every opaque construction element (`OpaqueWall`, `RoofElement`, `FloorElement`)
//! into a 5-node resistance-capacitance chain (`i = 0` internal surface, `i = 1..=3` interior
//! thermal mass nodes, `i = 4` external surface) coupled to the indoor air node via convective
//! exchange and to all other internal surfaces via linearized long-wave radiative exchange.

use mepr_core::{HOURS_PER_YEAR, HourlyWeatherRecord, MeprError, WeatherYear};
use serde::{Deserialize, Serialize};

use crate::envelope::{FloorExposure, OpaqueAssembly};
use crate::rts::ThermalZone;
use crate::solar::{apparent_solar_hour, solar_position};
use crate::validate::check_finite;

const NODES_PER_OPAQUE_ELEMENT: usize = 5;
const SEGMENTS_PER_OPAQUE_ELEMENT: usize = 4;
const DT_SECONDS: f64 = 3600.0;
const H_CONV_INTERNAL_W_M2_K: f64 = 2.5;
const H_RAD_INTERNAL_W_M2_K: f64 = 5.13;
const DEFAULT_H_EXT_W_M2_K: f64 = 25.0;
const AIR_FURNITURE_CAP_J_M2_K: f64 = 10_000.0;
const CP_AIR_J_KG_K: f64 = 1005.0;
const R_DRY_AIR_J_KG_K: f64 = 287.058;
const SOLAR_CONVECTIVE_FRAC: f64 = 0.10;
const INTERNAL_CONVECTIVE_FRAC: f64 = 0.40;
const GROUND_REFLECTANCE: f64 = 0.20;
const PIVOT_TOL: f64 = 1.0e-18;

const DAYS_BEFORE_MONTH: [u16; 12] = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];

/// Configuration for an ISO 52016-1:2017 annual hourly multi-node RC energy simulation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Iso52016Config {
    /// Indoor sensible heating setpoint temperature in degrees Celsius (`°C`, default `20.0`).
    pub heating_setpoint_c: f64,
    /// Indoor sensible cooling setpoint temperature in degrees Celsius (`°C`, default `27.0`).
    pub cooling_setpoint_c: f64,
    /// Number of warmup days simulated prior to recording annual totals (default `7`).
    pub warmup_days: usize,
    /// Undisturbed deep ground boundary temperature in degrees Celsius (`°C`, default `10.0`).
    pub ground_temp_c: f64,
}

impl Default for Iso52016Config {
    fn default() -> Self {
        Self {
            heating_setpoint_c: 20.0,
            cooling_setpoint_c: 27.0,
            warmup_days: 7,
            ground_temp_c: 10.0,
        }
    }
}

impl Iso52016Config {
    /// Validates setpoint ordering, finite temperatures, and warmup duration.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_finite(self.heating_setpoint_c, "heating_setpoint_c")?;
        check_finite(self.cooling_setpoint_c, "cooling_setpoint_c")?;
        check_finite(self.ground_temp_c, "ground_temp_c")?;
        if self.heating_setpoint_c > self.cooling_setpoint_c {
            return Err(MeprError::InvalidParameter(format!(
                "heating_setpoint_c ({}) must be <= cooling_setpoint_c ({})",
                self.heating_setpoint_c, self.cooling_setpoint_c
            )));
        }
        if self.warmup_days > 365 {
            return Err(MeprError::OutOfRange(format!(
                "warmup_days must be within 0..=365, got {}",
                self.warmup_days
            )));
        }
        Ok(())
    }
}

/// Annual sensible heating/cooling energy and peak thermal load summary from ISO 52016-1.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Iso52016AnnualResult {
    /// Total annual sensible heating energy demand in `kWh`.
    pub annual_heating_kwh: f64,
    /// Total annual sensible cooling energy demand in `kWh`.
    pub annual_cooling_kwh: f64,
    /// Peak hourly sensible heating load in `kW`.
    pub peak_heating_kw: f64,
    /// Peak hourly sensible cooling load in `kW`.
    pub peak_cooling_kw: f64,
    /// Minimum indoor air temperature observed across the 8760-hour year (`°C`).
    pub min_indoor_temp_c: f64,
    /// Maximum indoor air temperature observed across the 8760-hour year (`°C`).
    pub max_indoor_temp_c: f64,
    /// Total coupled RC nodes in the thermal network (`1 + 5 * num_opaque_elements`).
    pub total_rc_nodes: usize,
}

#[derive(Debug, Clone, Copy)]
enum ExternalBoundary {
    Outdoor {
        azimuth_deg: f64,
        tilt_deg: f64,
        solar_absorptance: f64,
    },
    AmbientNoSolar,
    FixedTemp(f64),
}

struct OpaqueRcElement {
    area_m2: f64,
    /// Conductance between consecutive nodes `(i, i + 1)` in `W/K` for `i = 0..4`.
    g_seg_w_k: [f64; SEGMENTS_PER_OPAQUE_ELEMENT],
    /// Thermal capacitance of nodes `i = 0..5` in `J/K` (`0` = internal surface, `4` = external).
    c_node_j_k: [f64; NODES_PER_OPAQUE_ELEMENT],
    /// External surface conductance `h_ext * area` in `W/K`.
    g_ext_w_k: f64,
    boundary: ExternalBoundary,
}

/// Discretizes an [`OpaqueAssembly`] into 5 RC nodes ordered from internal surface (`i = 0`)
/// to external surface (`i = 4`), conserving both total thermal resistance and areal heat capacity.
fn discretize_opaque_assembly(
    assembly: &OpaqueAssembly,
    area_m2: f64,
    boundary: ExternalBoundary,
) -> Result<OpaqueRcElement, MeprError> {
    let r_layers = assembly.r_layers()?;
    let r_seg = (r_layers / SEGMENTS_PER_OPAQUE_ELEMENT as f64).max(1.0e-6);
    let g_seg = area_m2 / r_seg;

    // Distribute each layer's areal heat capacity onto the 5 nodes by integrating piecewise-linear
    // hat basis functions along the cumulative thermal resistance coordinate from interior (0)
    // to exterior (R_layers). Layers in OpaqueAssembly are stored exterior-to-interior, so iterate
    // in reverse to walk interior-to-exterior.
    let mut c_areal = [0.0_f64; NODES_PER_OPAQUE_ELEMENT];
    let mut r_cursor = 0.0_f64;
    for layer in assembly.layers.iter().rev() {
        let r_l = layer.thermal_resistance()?;
        let c_l = layer.areal_heat_capacity()?;
        let r_start = r_cursor;
        let r_end = r_cursor + r_l;
        r_cursor = r_end;

        if c_l <= 0.0 {
            continue;
        }
        if r_l <= 1.0e-12 {
            let seg = ((r_start / r_seg).floor() as usize).min(SEGMENTS_PER_OPAQUE_ELEMENT - 1);
            let xi = ((r_start - seg as f64 * r_seg) / r_seg).clamp(0.0, 1.0);
            c_areal[seg] += (1.0 - xi) * c_l;
            c_areal[seg + 1] += xi * c_l;
            continue;
        }

        for seg in 0..SEGMENTS_PER_OPAQUE_ELEMENT {
            let seg_lo = seg as f64 * r_seg;
            let seg_hi = (seg + 1) as f64 * r_seg;
            let overlap_lo = r_start.max(seg_lo);
            let overlap_hi = r_end.min(seg_hi);
            if overlap_hi > overlap_lo {
                let frac = (overlap_hi - overlap_lo) / r_l;
                let c_sub = c_l * frac;
                let mid = 0.5 * (overlap_lo + overlap_hi);
                let xi = ((mid - seg_lo) / r_seg).clamp(0.0, 1.0);
                c_areal[seg] += (1.0 - xi) * c_sub;
                c_areal[seg + 1] += xi * c_sub;
            }
        }
    }

    let mut c_node_j_k = [0.0_f64; NODES_PER_OPAQUE_ELEMENT];
    for i in 0..NODES_PER_OPAQUE_ELEMENT {
        c_node_j_k[i] = c_areal[i] * area_m2;
    }

    let h_ext = if assembly.surface_film.r_out_m2_k_w > 0.0 {
        1.0 / assembly.surface_film.r_out_m2_k_w
    } else {
        DEFAULT_H_EXT_W_M2_K
    };

    Ok(OpaqueRcElement {
        area_m2,
        g_seg_w_k: [g_seg; SEGMENTS_PER_OPAQUE_ELEMENT],
        c_node_j_k,
        g_ext_w_k: h_ext * area_m2,
        boundary,
    })
}

fn day_of_year_from_record(rec: &HourlyWeatherRecord) -> u16 {
    let m_idx = usize::from(rec.month.saturating_sub(1)).min(11);
    (DAYS_BEFORE_MONTH[m_idx] + u16::from(rec.day)).clamp(1, 365)
}

fn tilted_irradiance_w_m2(
    rec: &HourlyWeatherRecord,
    sun_enu: [f64; 3],
    tilt_deg: f64,
    azimuth_deg: f64,
) -> f64 {
    let sin_alt = sun_enu[2];
    if sin_alt <= 0.0 || (rec.dni_w_m2 <= 0.0 && rec.dhi_w_m2 <= 0.0 && rec.ghi_w_m2 <= 0.0) {
        return 0.0;
    }
    let tilt = tilt_deg.to_radians();
    let az = azimuth_deg.to_radians();
    let normal = [tilt.sin() * az.sin(), tilt.sin() * az.cos(), tilt.cos()];
    let cos_theta =
        (sun_enu[0] * normal[0] + sun_enu[1] * normal[1] + sun_enu[2] * normal[2]).clamp(-1.0, 1.0);

    let beam = rec.dni_w_m2 * cos_theta.max(0.0);
    let y = (0.55 + 0.437 * cos_theta + 0.313 * cos_theta * cos_theta).max(0.45);
    let diffuse = if tilt_deg <= 90.0 {
        rec.dhi_w_m2 * (y * tilt.sin() + tilt.cos())
    } else {
        rec.dhi_w_m2 * (y * tilt.sin())
    };
    let ground = rec.ghi_w_m2 * GROUND_REFLECTANCE * 0.5 * (1.0 - tilt.cos());
    (beam + diffuse + ground).max(0.0)
}

fn sun_enu_from_weather(
    weather: &WeatherYear,
    rec: &HourlyWeatherRecord,
) -> Result<[f64; 3], MeprError> {
    let doy = day_of_year_from_record(rec);
    let local_hour = (f64::from(rec.hour) - 0.5).clamp(0.0, 24.0);
    let std_meridian = (weather.site.timezone_hours * 15.0).clamp(-180.0, 180.0);
    let ast = apparent_solar_hour(local_hour, weather.site.longitude_deg, std_meridian, doy)?;
    let pos = solar_position(
        weather.site.latitude_deg,
        weather.site.longitude_deg,
        doy,
        ast,
    )?;

    let alt = pos.altitude_deg.to_radians();
    let az = pos.azimuth_deg.to_radians();
    Ok([alt.cos() * az.sin(), alt.cos() * az.cos(), alt.sin()])
}

/// Solves `A * [x1, x2] = [b1, b2]` via `f64` Gaussian elimination with partial pivoting.
fn solve_linear_two_rhs(
    n: usize,
    matrix: &mut [f64],
    rhs1: &mut [f64],
    rhs2: &mut [f64],
) -> Result<(), MeprError> {
    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_abs = matrix[col * n + col].abs();
        for row in (col + 1)..n {
            let cand = matrix[row * n + col].abs();
            if cand > pivot_abs {
                pivot_abs = cand;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs < PIVOT_TOL {
            return Err(MeprError::ConvergenceFailed(
                "ISO 52016-1 RC thermal matrix is singular or ill-conditioned".to_string(),
            ));
        }

        if pivot_row != col {
            for k in col..n {
                matrix.swap(col * n + k, pivot_row * n + k);
            }
            rhs1.swap(col, pivot_row);
            rhs2.swap(col, pivot_row);
        }

        let pivot_val = matrix[col * n + col];
        for row in (col + 1)..n {
            let factor = matrix[row * n + col] / pivot_val;
            if factor == 0.0 {
                continue;
            }
            matrix[row * n + col] = 0.0;
            for k in (col + 1)..n {
                matrix[row * n + k] -= factor * matrix[col * n + k];
            }
            rhs1[row] -= factor * rhs1[col];
            rhs2[row] -= factor * rhs2[col];
        }
    }

    for row in (0..n).rev() {
        let mut sum1 = rhs1[row];
        let mut sum2 = rhs2[row];
        for k in (row + 1)..n {
            let a_rk = matrix[row * n + k];
            sum1 -= a_rk * rhs1[k];
            sum2 -= a_rk * rhs2[k];
        }
        let diag = matrix[row * n + row];
        rhs1[row] = sum1 / diag;
        rhs2[row] = sum2 / diag;
    }

    Ok(())
}

/// Runs an ISO 52016-1:2017 multi-node RC annual hourly thermal simulation over an 8760-hour
/// [`WeatherYear`].
///
/// Builds a coupled implicit backward-Euler (`dt = 3600 s`) linear system over the indoor air node
/// and 5-node RC chains for every opaque wall, roof, and floor assembly in `zone.envelope`.
/// Each hour evaluates the free-floating indoor air temperature first and then computes exact
/// sensible heating or cooling power whenever the zone exits the `[heating_setpoint_c,
/// cooling_setpoint_c]` deadband.
pub fn solve_iso52016_annual(
    zone: &ThermalZone,
    weather: &WeatherYear,
    config: &Iso52016Config,
) -> Result<Iso52016AnnualResult, MeprError> {
    zone.validate()?;
    weather.validate()?;
    config.validate()?;

    let mut elements = Vec::new();
    for wall in &zone.envelope.walls {
        elements.push(discretize_opaque_assembly(
            &wall.assembly,
            wall.area_m2,
            ExternalBoundary::Outdoor {
                azimuth_deg: wall.azimuth_deg,
                tilt_deg: wall.tilt_deg,
                solar_absorptance: wall.solar_absorptance,
            },
        )?);
    }
    for roof in &zone.envelope.roofs {
        elements.push(discretize_opaque_assembly(
            &roof.assembly,
            roof.area_m2,
            ExternalBoundary::Outdoor {
                azimuth_deg: roof.azimuth_deg,
                tilt_deg: roof.tilt_deg,
                solar_absorptance: roof.solar_absorptance,
            },
        )?);
    }

    let mut direct_ground_conductances: Vec<(f64, Option<f64>)> = Vec::new();
    for floor in &zone.envelope.floors {
        match (&floor.assembly, floor.exposure) {
            (Some(assembly), FloorExposure::Ambient) => {
                elements.push(discretize_opaque_assembly(
                    assembly,
                    floor.area_m2,
                    ExternalBoundary::AmbientNoSolar,
                )?);
            }
            (Some(assembly), FloorExposure::BoundaryTemp { temp_c }) => {
                elements.push(discretize_opaque_assembly(
                    assembly,
                    floor.area_m2,
                    ExternalBoundary::FixedTemp(temp_c),
                )?);
            }
            (Some(assembly), FloorExposure::SlabOnGrade { ground_temp_c, .. }) => {
                elements.push(discretize_opaque_assembly(
                    assembly,
                    floor.area_m2,
                    ExternalBoundary::FixedTemp(ground_temp_c.unwrap_or(config.ground_temp_c)),
                )?);
            }
            (
                None,
                FloorExposure::SlabOnGrade {
                    perimeter_m,
                    f_factor_w_m_k,
                    ground_temp_c,
                },
            ) => {
                direct_ground_conductances.push((perimeter_m * f_factor_w_m_k, ground_temp_c));
            }
            (None, FloorExposure::Ambient | FloorExposure::BoundaryTemp { .. }) => {
                return Err(MeprError::InvalidParameter(
                    "FloorElement requires an OpaqueAssembly for Ambient/BoundaryTemp exposure"
                        .to_string(),
                ));
            }
        }
    }

    let num_elements = elements.len();
    let n_nodes = 1 + num_elements * NODES_PER_OPAQUE_ELEMENT;
    let total_opaque_area: f64 = elements.iter().map(|e| e.area_m2).sum();
    let total_glazing_ua: f64 = zone
        .envelope
        .glazing
        .iter()
        .map(|g| g.area_m2 * g.assembly.u_value_w_m2_k)
        .sum();

    // Node capacitances divided by dt = 3600 s (`W/K`)
    let mut c_over_dt = vec![0.0_f64; n_nodes];
    c_over_dt[0] = AIR_FURNITURE_CAP_J_M2_K * zone.floor_area_m2 / DT_SECONDS;
    for (el_idx, elem) in elements.iter().enumerate() {
        let base = 1 + el_idx * NODES_PER_OPAQUE_ELEMENT;
        for i in 0..NODES_PER_OPAQUE_ELEMENT {
            c_over_dt[base + i] = elem.c_node_j_k[i] / DT_SECONDS;
        }
    }

    // Pre-assemble time-invariant static conductance matrix `K_static + diag(C / dt)`
    let mut base_matrix = vec![0.0_f64; n_nodes * n_nodes];
    for i in 0..n_nodes {
        base_matrix[i * n_nodes + i] += c_over_dt[i];
    }

    // Glazing conduction between air node (0) and outdoor air
    base_matrix[0] += total_glazing_ua;

    // Direct slab-on-grade F-factor conduction (when no opaque floor assembly is attached)
    for &(ua, _) in &direct_ground_conductances {
        base_matrix[0] += ua;
    }

    // Per-element internal convection, conduction chain, and external boundary conductance
    for (el_idx, elem) in elements.iter().enumerate() {
        let base = 1 + el_idx * NODES_PER_OPAQUE_ELEMENT;
        let g_conv = H_CONV_INTERNAL_W_M2_K * elem.area_m2;

        // Air (0) <-> internal surface (base)
        base_matrix[0] += g_conv;
        base_matrix[base * n_nodes + base] += g_conv;
        base_matrix[base] -= g_conv;
        base_matrix[base * n_nodes] -= g_conv;

        // Internal 5-node conduction chain: (base+i) <-> (base+i+1)
        for (seg, &g) in elem.g_seg_w_k.iter().enumerate() {
            let u = base + seg;
            let v = u + 1;
            base_matrix[u * n_nodes + u] += g;
            base_matrix[v * n_nodes + v] += g;
            base_matrix[u * n_nodes + v] -= g;
            base_matrix[v * n_nodes + u] -= g;
        }

        // External surface (base + 4) -> boundary temperature
        let ext_node = base + (NODES_PER_OPAQUE_ELEMENT - 1);
        base_matrix[ext_node * n_nodes + ext_node] += elem.g_ext_w_k;
    }

    // Linearized long-wave radiative exchange between all internal opaque surface nodes (`i = 0`)
    if total_opaque_area > 0.0 && num_elements > 1 {
        for a in 0..num_elements {
            let idx_a = 1 + a * NODES_PER_OPAQUE_ELEMENT;
            for b in (a + 1)..num_elements {
                let idx_b = 1 + b * NODES_PER_OPAQUE_ELEMENT;
                let g_rad = H_RAD_INTERNAL_W_M2_K * elements[a].area_m2 * elements[b].area_m2
                    / total_opaque_area;
                base_matrix[idx_a * n_nodes + idx_a] += g_rad;
                base_matrix[idx_b * n_nodes + idx_b] += g_rad;
                base_matrix[idx_a * n_nodes + idx_b] -= g_rad;
                base_matrix[idx_b * n_nodes + idx_a] -= g_rad;
            }
        }
    }

    let init_temp = 0.5 * (config.heating_setpoint_c + config.cooling_setpoint_c);
    let mut temps = vec![init_temp; n_nodes];
    let mut work_matrix = vec![0.0_f64; n_nodes * n_nodes];
    let mut rhs_free = vec![0.0_f64; n_nodes];
    let mut rhs_unit = vec![0.0_f64; n_nodes];

    let warmup_hours = config.warmup_days * 24;
    let total_steps = warmup_hours + HOURS_PER_YEAR;

    let mut annual_heating_wh = 0.0_f64;
    let mut annual_cooling_wh = 0.0_f64;
    let mut peak_heating_w = 0.0_f64;
    let mut peak_cooling_w = 0.0_f64;
    let mut min_indoor_temp_c = f64::INFINITY;
    let mut max_indoor_temp_c = f64::NEG_INFINITY;

    for step in 0..total_steps {
        let hour_idx = if step < warmup_hours {
            step % HOURS_PER_YEAR
        } else {
            step - warmup_hours
        };
        let rec = &weather.records[hour_idx];
        let hour_of_day = usize::from(rec.hour.saturating_sub(1)).min(23);
        let t_out = rec.dry_bulb_c;

        let sun_enu = sun_enu_from_weather(weather, rec)?;

        // Ventilation + infiltration thermal conductance (`W/K`)
        let rho_air = rec.pressure_pa / (R_DRY_AIR_J_KG_K * (t_out + 273.15).max(150.0));
        let v_dot =
            zone.infiltration_m3_s + zone.ventilation_m3_s * zone.ventilation_schedule[hour_of_day];
        let h_ve = rho_air * CP_AIR_J_KG_K * v_dot;

        // Internal sensible heat gains (`W`)
        let q_int = zone.internal_load.occupants
            * zone.internal_load.sensible_per_person_w
            * zone.internal_load.occupancy_schedule[hour_of_day]
            + zone.internal_load.lighting_w * zone.internal_load.lighting_schedule[hour_of_day]
            + zone.internal_load.equipment_w * zone.internal_load.equipment_schedule[hour_of_day];

        // Transmitted glazing solar heat gain (`W`)
        let mut q_sol_glazing = 0.0_f64;
        for glazing in &zone.envelope.glazing {
            let irr = tilted_irradiance_w_m2(rec, sun_enu, glazing.tilt_deg, glazing.azimuth_deg);
            q_sol_glazing +=
                glazing.area_m2 * glazing.assembly.shgc * glazing.external_shading_factor * irr;
        }

        // Copy static matrix and add hourly ventilation conductance to air diagonal
        work_matrix.copy_from_slice(&base_matrix);
        work_matrix[0] += h_ve;

        // Build RHS vectors (`rhs_free` for free-floating step, `rhs_unit = e_0` for HVAC sensitivity)
        for i in 0..n_nodes {
            rhs_free[i] = c_over_dt[i] * temps[i];
            rhs_unit[i] = 0.0;
        }
        rhs_unit[0] = 1.0;

        // Air node forcing: ventilation, glazing conduction, direct ground conduction, convective gains
        let q_conv_gains = INTERNAL_CONVECTIVE_FRAC * q_int + SOLAR_CONVECTIVE_FRAC * q_sol_glazing;
        rhs_free[0] += (h_ve + total_glazing_ua) * t_out + q_conv_gains;
        for &(ua, g_temp) in &direct_ground_conductances {
            rhs_free[0] += ua * g_temp.unwrap_or(config.ground_temp_c);
        }

        // Radiant internal and solar gains distributed area-weighted across opaque internal surfaces
        let q_rad_total = (1.0 - INTERNAL_CONVECTIVE_FRAC) * q_int
            + (1.0 - SOLAR_CONVECTIVE_FRAC) * q_sol_glazing;
        if total_opaque_area <= 0.0 {
            rhs_free[0] += q_rad_total;
        }

        for (el_idx, elem) in elements.iter().enumerate() {
            let base = 1 + el_idx * NODES_PER_OPAQUE_ELEMENT;
            if total_opaque_area > 0.0 {
                rhs_free[base] += q_rad_total * (elem.area_m2 / total_opaque_area);
            }

            let ext_node = base + (NODES_PER_OPAQUE_ELEMENT - 1);
            match elem.boundary {
                ExternalBoundary::Outdoor {
                    azimuth_deg,
                    tilt_deg,
                    solar_absorptance,
                } => {
                    let irr = tilted_irradiance_w_m2(rec, sun_enu, tilt_deg, azimuth_deg);
                    let q_sol_ext = elem.area_m2 * solar_absorptance * irr;
                    rhs_free[ext_node] += elem.g_ext_w_k * t_out + q_sol_ext;
                }
                ExternalBoundary::AmbientNoSolar => {
                    rhs_free[ext_node] += elem.g_ext_w_k * t_out;
                }
                ExternalBoundary::FixedTemp(t_b) => {
                    rhs_free[ext_node] += elem.g_ext_w_k * t_b;
                }
            }
        }

        solve_linear_two_rhs(n_nodes, &mut work_matrix, &mut rhs_free, &mut rhs_unit)?;

        let t_air_free = rhs_free[0];
        let u_air = rhs_unit[0];
        if !u_air.is_finite() || u_air <= 0.0 {
            return Err(MeprError::ConvergenceFailed(
                "non-positive air-node thermal sensitivity in ISO 52016-1 solver".to_string(),
            ));
        }

        let (q_h_w, q_c_w, q_hvac_w) = if t_air_free < config.heating_setpoint_c {
            let q = (config.heating_setpoint_c - t_air_free) / u_air;
            (q, 0.0, q)
        } else if t_air_free > config.cooling_setpoint_c {
            let q = (t_air_free - config.cooling_setpoint_c) / u_air;
            (0.0, q, -q)
        } else {
            (0.0, 0.0, 0.0)
        };

        for i in 0..n_nodes {
            temps[i] = rhs_free[i] + q_hvac_w * rhs_unit[i];
        }

        if step >= warmup_hours {
            annual_heating_wh += q_h_w;
            annual_cooling_wh += q_c_w;
            if q_h_w > peak_heating_w {
                peak_heating_w = q_h_w;
            }
            if q_c_w > peak_cooling_w {
                peak_cooling_w = q_c_w;
            }
            let t_air = temps[0];
            if t_air < min_indoor_temp_c {
                min_indoor_temp_c = t_air;
            }
            if t_air > max_indoor_temp_c {
                max_indoor_temp_c = t_air;
            }
        }
    }

    Ok(Iso52016AnnualResult {
        annual_heating_kwh: annual_heating_wh / 1000.0,
        annual_cooling_kwh: annual_cooling_wh / 1000.0,
        peak_heating_kw: peak_heating_w / 1000.0,
        peak_cooling_kw: peak_cooling_w / 1000.0,
        min_indoor_temp_c,
        max_indoor_temp_c,
        total_rc_nodes: n_nodes,
    })
}

#[cfg(test)]
mod tests {
    use mepr_core::{MeprError, synthetic_bestest_denver_weather};

    use super::{Iso52016Config, solve_iso52016_annual};
    use crate::envelope::{
        FloorElement, GlazingAssembly, GlazingElement, MaterialLayer, OpaqueAssembly, OpaqueWall,
        RoofElement, SurfaceFilm, ZoneEnvelope,
    };
    use crate::rts::{InternalLoad, ThermalZone};

    fn build_bestest_zone(heavyweight: bool) -> Result<ThermalZone, MeprError> {
        let wall_layers = if heavyweight {
            // ASHRAE 140 BESTEST Case 900 wall (exterior -> interior)
            vec![
                MaterialLayer::new("wood_siding", 0.009, 0.14, 530.0, 900.0)?,
                MaterialLayer::new("foam_insulation", 0.0615, 0.04, 10.0, 1400.0)?,
                MaterialLayer::new("concrete_block", 0.100, 0.51, 1400.0, 1000.0)?,
            ]
        } else {
            // ASHRAE 140 BESTEST Case 600 wall (exterior -> interior)
            vec![
                MaterialLayer::new("wood_siding", 0.009, 0.14, 530.0, 900.0)?,
                MaterialLayer::new("fiberglass_quilt", 0.066, 0.04, 12.0, 840.0)?,
                MaterialLayer::new("plasterboard", 0.012, 0.16, 950.0, 840.0)?,
            ]
        };

        let roof_layers = vec![
            MaterialLayer::new("roof_deck", 0.019, 0.14, 530.0, 900.0)?,
            MaterialLayer::new("fiberglass_roof", 0.1118, 0.04, 12.0, 840.0)?,
            MaterialLayer::new("plasterboard_ceil", 0.010, 0.16, 950.0, 840.0)?,
        ];

        let floor_layers = if heavyweight {
            vec![
                MaterialLayer::new("underfloor_insul", 1.007, 0.04, 1.0, 100.0)?,
                MaterialLayer::new("concrete_slab", 0.080, 1.13, 1400.0, 1000.0)?,
            ]
        } else {
            vec![
                MaterialLayer::new("underfloor_insul", 1.003, 0.04, 1.0, 100.0)?,
                MaterialLayer::new("timber_floor", 0.025, 0.14, 650.0, 1200.0)?,
            ]
        };

        let wall_asm = OpaqueAssembly::new("bestest_wall", wall_layers, SurfaceFilm::iso_wall())?;
        let roof_asm = OpaqueAssembly::new("bestest_roof", roof_layers, SurfaceFilm::iso_roof())?;
        let floor_asm =
            OpaqueAssembly::new("bestest_floor", floor_layers, SurfaceFilm::iso_wall())?;

        // 8 m (E-W) x 6 m (N-S) x 2.7 m (H); 12 m^2 south-facing double-clear glazing
        let glazing_asm = GlazingAssembly::from_shgc("bestest_double_clear", 3.0, 0.789, 0.75)?;
        let south_window = GlazingElement::window("south_window", glazing_asm, 12.0, 180.0)?;

        let envelope = ZoneEnvelope {
            walls: vec![
                OpaqueWall::vertical("north_wall", wall_asm.clone(), 21.6, 0.0, 0.6)?,
                OpaqueWall::vertical("east_wall", wall_asm.clone(), 16.2, 90.0, 0.6)?,
                OpaqueWall::vertical("south_wall", wall_asm.clone(), 9.6, 180.0, 0.6)?,
                OpaqueWall::vertical("west_wall", wall_asm, 16.2, 270.0, 0.6)?,
            ],
            roofs: vec![RoofElement::flat("roof", roof_asm, 48.0, 0.6)?],
            glazing: vec![south_window],
            floors: vec![FloorElement::over_boundary("floor", floor_asm, 48.0, 10.0)?],
        };

        let internal_load = InternalLoad {
            equipment_w: 200.0,
            ..InternalLoad::default()
        };

        // 0.5 ACH infiltration on 129.6 m^3 volume = 0.018 m^3/s
        ThermalZone::new(
            if heavyweight {
                "BESTEST_900"
            } else {
                "BESTEST_600"
            },
            envelope,
            48.0,
            27.0,
            0.5,
            20.0,
            internal_load,
            0.0,
            0.018,
        )
    }

    #[test]
    fn bestest_case_600_vs_900_thermal_mass_and_energy_bands() -> Result<(), MeprError> {
        let weather = synthetic_bestest_denver_weather();
        let config = Iso52016Config::default();

        let case_600 = build_bestest_zone(false)?;
        let case_900 = build_bestest_zone(true)?;

        let res_600 = solve_iso52016_annual(&case_600, &weather, &config)?;
        let res_900 = solve_iso52016_annual(&case_900, &weather, &config)?;

        // 1 air node + 6 opaque elements * 5 nodes = 31 RC nodes (> 20)
        assert_eq!(res_600.total_rc_nodes, 31);
        assert_eq!(res_900.total_rc_nodes, 31);
        assert!(res_600.total_rc_nodes > 20);

        // Setpoint deadband enforcement
        assert!(res_600.min_indoor_temp_c >= config.heating_setpoint_c - 1.0e-6);
        assert!(res_600.max_indoor_temp_c <= config.cooling_setpoint_c + 1.0e-6);
        assert!(res_900.min_indoor_temp_c >= config.heating_setpoint_c - 1.0e-6);
        assert!(res_900.max_indoor_temp_c <= config.cooling_setpoint_c + 1.0e-6);

        // High-mass concrete (Case 900) reduces annual heating, annual cooling, and peak loads
        // compared to lightweight Case 600 with matching steady-state U-values
        assert!(
            res_900.annual_heating_kwh < res_600.annual_heating_kwh,
            "Case 900 heating ({:.1} kWh) must be < Case 600 ({:.1} kWh)",
            res_900.annual_heating_kwh,
            res_600.annual_heating_kwh
        );
        assert!(
            res_900.annual_cooling_kwh < res_600.annual_cooling_kwh,
            "Case 900 cooling ({:.1} kWh) must be < Case 600 ({:.1} kWh)",
            res_900.annual_cooling_kwh,
            res_600.annual_cooling_kwh
        );
        assert!(
            res_900.peak_cooling_kw < res_600.peak_cooling_kw,
            "Case 900 peak cooling ({:.2} kW) must be < Case 600 ({:.2} kW)",
            res_900.peak_cooling_kw,
            res_600.peak_cooling_kw
        );
        assert!(
            res_900.peak_heating_kw < res_600.peak_heating_kw,
            "Case 900 peak heating ({:.2} kW) must be < Case 600 ({:.2} kW)",
            res_900.peak_heating_kw,
            res_600.peak_heating_kw
        );

        // Physical ASHRAE 140 / BESTEST reference energy and peak-load bands
        assert!(
            (1_500.0..=9_000.0).contains(&res_600.annual_heating_kwh),
            "Case 600 annual heating out of band: {}",
            res_600.annual_heating_kwh
        );
        assert!(
            (2_500.0..=12_000.0).contains(&res_600.annual_cooling_kwh),
            "Case 600 annual cooling out of band: {}",
            res_600.annual_cooling_kwh
        );
        assert!(
            (1.5..=7.5).contains(&res_600.peak_heating_kw),
            "Case 600 peak heating out of band: {}",
            res_600.peak_heating_kw
        );
        assert!(
            (3.0..=10.0).contains(&res_600.peak_cooling_kw),
            "Case 600 peak cooling out of band: {}",
            res_600.peak_cooling_kw
        );
        assert!(
            (300.0..=5_000.0).contains(&res_900.annual_heating_kwh),
            "Case 900 annual heating out of band: {}",
            res_900.annual_heating_kwh
        );
        assert!(
            (500.0..=7_000.0).contains(&res_900.annual_cooling_kwh),
            "Case 900 annual cooling out of band: {}",
            res_900.annual_cooling_kwh
        );

        Ok(())
    }
}
