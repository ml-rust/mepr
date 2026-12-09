//! EPW and TMY3 8760-hour typical meteorological year weather parsers and synthetic climate
//! generation for annual building energy and daylight simulations.

use std::f64::consts::PI;

use serde::{Deserialize, Serialize};

use crate::error::{
    MeprError, check_finite, check_non_empty, check_non_negative, check_positive, check_range,
};
use crate::psychro::STANDARD_ATMOSPHERIC_PA;

/// Number of hourly records in a standard non-leap meteorological year (`365 * 24`).
pub const HOURS_PER_YEAR: usize = 8760;

const DAYS_PER_MONTH: [u8; 12] = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31];
const ELEVATION_PRESSURE_COEFF: f64 = 2.255_77e-5;
const ELEVATION_PRESSURE_EXP: f64 = 5.2559;

/// Geographic metadata for an 8760-hour weather file site.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeatherSiteMetadata {
    /// City or weather station name.
    pub city: String,
    /// Site latitude in decimal degrees (`-90.0..=90.0`, positive north).
    pub latitude_deg: f64,
    /// Site longitude in decimal degrees (`-180.0..=180.0`, positive east).
    pub longitude_deg: f64,
    /// Standard time zone offset from UTC in hours (`-12.0..=14.0`).
    pub timezone_hours: f64,
    /// Site elevation above mean sea level in meters (`-500.0..=9000.0`).
    pub elevation_m: f64,
}

impl WeatherSiteMetadata {
    /// Validates site metadata bounds and station name.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.city, "city")?;
        check_range(self.latitude_deg, -90.0, 90.0, "latitude_deg")?;
        check_range(self.longitude_deg, -180.0, 180.0, "longitude_deg")?;
        check_range(self.timezone_hours, -12.0, 14.0, "timezone_hours")?;
        check_range(self.elevation_m, -500.0, 9000.0, "elevation_m")?;
        Ok(())
    }
}

/// Single hourly meteorological observation in SI units.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct HourlyWeatherRecord {
    /// Calendar month (`1..=12`).
    pub month: u8,
    /// Day of month (`1..=31`).
    pub day: u8,
    /// Hour of day (`1..=24`, ending-hour convention per EPW/TMY3).
    pub hour: u8,
    /// Outdoor dry-bulb air temperature in degrees Celsius (`°C`).
    pub dry_bulb_c: f64,
    /// Outdoor relative humidity in percent (`0.0..=100.0`).
    pub rel_humidity_pct: f64,
    /// Atmospheric station pressure in Pascals (`Pa`).
    pub pressure_pa: f64,
    /// Global horizontal irradiance in `W/m^2`.
    pub ghi_w_m2: f64,
    /// Direct normal irradiance in `W/m^2`.
    pub dni_w_m2: f64,
    /// Diffuse horizontal irradiance in `W/m^2`.
    pub dhi_w_m2: f64,
    /// Outdoor wind speed in `m/s`.
    pub wind_speed_m_s: f64,
}

impl HourlyWeatherRecord {
    /// Validates calendar fields and physical bounds for this hourly record.
    pub fn validate(&self) -> Result<(), MeprError> {
        if !(1..=12).contains(&self.month) {
            return Err(MeprError::OutOfRange(format!(
                "month must be within 1..=12, got {}",
                self.month
            )));
        }
        let max_day = DAYS_PER_MONTH[usize::from(self.month - 1)];
        if self.day < 1 || self.day > max_day {
            return Err(MeprError::OutOfRange(format!(
                "day must be within 1..={max_day} for month {}, got {}",
                self.month, self.day
            )));
        }
        if !(1..=24).contains(&self.hour) {
            return Err(MeprError::OutOfRange(format!(
                "hour must be within 1..=24, got {}",
                self.hour
            )));
        }
        check_finite(self.dry_bulb_c, "dry_bulb_c")?;
        check_range(self.rel_humidity_pct, 0.0, 100.0, "rel_humidity_pct")?;
        check_positive(self.pressure_pa, "pressure_pa")?;
        check_non_negative(self.ghi_w_m2, "ghi_w_m2")?;
        check_non_negative(self.dni_w_m2, "dni_w_m2")?;
        check_non_negative(self.dhi_w_m2, "dhi_w_m2")?;
        check_non_negative(self.wind_speed_m_s, "wind_speed_m_s")?;
        Ok(())
    }
}

/// Complete 8760-hour annual meteorological dataset with site metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WeatherYear {
    /// Site geographic coordinates, time zone, and elevation.
    pub site: WeatherSiteMetadata,
    /// Hourly meteorological records (`records.len() == 8760`).
    pub records: Vec<HourlyWeatherRecord>,
}

impl WeatherYear {
    /// Validates site metadata, exact 8760-hour record count, and every hourly record.
    pub fn validate(&self) -> Result<(), MeprError> {
        self.site.validate()?;
        if self.records.len() != HOURS_PER_YEAR {
            return Err(MeprError::InvalidParameter(format!(
                "weather year must contain exactly {HOURS_PER_YEAR} hourly records, got {}",
                self.records.len()
            )));
        }
        for record in &self.records {
            record.validate()?;
        }
        Ok(())
    }
}

fn barometric_pressure_pa(elevation_m: f64) -> f64 {
    let base = (1.0 - ELEVATION_PRESSURE_COEFF * elevation_m).max(0.1);
    STANDARD_ATMOSPHERIC_PA * base.powf(ELEVATION_PRESSURE_EXP)
}

fn split_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut in_quotes = false;
    for ch in line.chars() {
        match ch {
            '"' => in_quotes = !in_quotes,
            ',' if !in_quotes => {
                fields.push(current.trim().to_string());
                current.clear();
            }
            _ => current.push(ch),
        }
    }
    fields.push(current.trim().to_string());
    fields
}

fn parse_f64_field(fields: &[String], idx: usize, name: &str) -> Result<f64, MeprError> {
    let raw = fields
        .get(idx)
        .ok_or_else(|| MeprError::InvalidParameter(format!("missing column {idx} ({name})")))?;
    let val = raw.parse::<f64>().map_err(|_| {
        MeprError::InvalidParameter(format!("invalid float in column {idx} ({name}): '{raw}'"))
    })?;
    check_finite(val, name)?;
    Ok(val)
}

fn parse_u8_field(fields: &[String], idx: usize, name: &str) -> Result<u8, MeprError> {
    let raw = fields
        .get(idx)
        .ok_or_else(|| MeprError::InvalidParameter(format!("missing column {idx} ({name})")))?;
    raw.parse::<u8>().map_err(|_| {
        MeprError::InvalidParameter(format!("invalid integer in column {idx} ({name}): '{raw}'"))
    })
}

fn parse_opt_f64(fields: &[String], idx: usize) -> Option<f64> {
    let raw = fields.get(idx)?;
    if raw.is_empty() {
        return None;
    }
    let val = raw.parse::<f64>().ok()?;
    if val.is_finite() { Some(val) } else { None }
}

fn sanitize_dry_bulb(raw: Option<f64>, fallback: f64) -> f64 {
    match raw {
        Some(v) if (-90.0..99.0).contains(&v) => v,
        _ => fallback,
    }
}

fn sanitize_rh(raw: Option<f64>, fallback: f64) -> f64 {
    match raw {
        Some(v) if (0.0..=100.0).contains(&v) => v,
        Some(v) if v > 100.0 && v < 900.0 => 100.0,
        _ => fallback,
    }
}

fn sanitize_pressure_pa(raw: Option<f64>, scale: f64, fallback: f64) -> f64 {
    match raw {
        Some(v) if v > 0.0 && v < 999_000.0 => {
            let scaled = v * scale;
            if (30_000.0..=120_000.0).contains(&scaled) {
                scaled
            } else {
                fallback
            }
        }
        _ => fallback,
    }
}

fn sanitize_irradiance(raw: Option<f64>) -> f64 {
    match raw {
        Some(v) if (0.0..9990.0).contains(&v) => v,
        _ => 0.0,
    }
}

fn sanitize_wind_speed(raw: Option<f64>, fallback: f64) -> f64 {
    match raw {
        Some(v) if (0.0..200.0).contains(&v) => v,
        _ => fallback,
    }
}

fn is_epw_header_line(line: &str) -> bool {
    let first = line.split(',').next().unwrap_or("").trim();
    first.is_empty() || !first.chars().all(|c| c.is_ascii_digit())
}

/// Parses an EnergyPlus Weather (`.epw`) text payload into a validated 8760-hour [`WeatherYear`].
///
/// Reads site coordinates from the `LOCATION` header line, skips standard EPW metadata headers,
/// parses 8760 comma-separated hourly records, and replaces standard EPW missing-value sentinels
/// (`99.9`, `999`, `9999`, `999999`) with clean physical fallbacks.
pub fn parse_epw(text: &str) -> Result<WeatherYear, MeprError> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let location_line = lines.next().ok_or_else(|| {
        MeprError::InvalidParameter("EPW input is empty; missing LOCATION header".to_string())
    })?;
    let loc_fields = split_csv_line(location_line);
    if loc_fields.len() < 10 || !loc_fields[0].eq_ignore_ascii_case("LOCATION") {
        return Err(MeprError::InvalidParameter(
            "EPW first line must be a LOCATION header with at least 10 comma-separated fields"
                .to_string(),
        ));
    }

    let city = loc_fields[1].clone();
    let latitude_deg = parse_f64_field(&loc_fields, 6, "latitude_deg")?;
    let longitude_deg = parse_f64_field(&loc_fields, 7, "longitude_deg")?;
    let timezone_hours = parse_f64_field(&loc_fields, 8, "timezone_hours")?;
    let elevation_m = parse_f64_field(&loc_fields, 9, "elevation_m")?;

    let site = WeatherSiteMetadata {
        city,
        latitude_deg,
        longitude_deg,
        timezone_hours,
        elevation_m,
    };
    site.validate()?;

    let default_pressure = barometric_pressure_pa(site.elevation_m);
    let mut prev_db = 15.0;
    let mut prev_rh = 50.0;
    let mut prev_pressure = default_pressure;
    let mut prev_wind = 3.0;

    let mut records = Vec::with_capacity(HOURS_PER_YEAR);
    for line in lines {
        if is_epw_header_line(line) {
            continue;
        }
        let fields = split_csv_line(line);
        if fields.len() < 22 {
            return Err(MeprError::InvalidParameter(format!(
                "EPW data row has {} columns, expected at least 22",
                fields.len()
            )));
        }

        let month = parse_u8_field(&fields, 1, "month")?;
        let day = parse_u8_field(&fields, 2, "day")?;
        let hour = parse_u8_field(&fields, 3, "hour")?;

        let dry_bulb_c = sanitize_dry_bulb(parse_opt_f64(&fields, 6), prev_db);
        let rel_humidity_pct = sanitize_rh(parse_opt_f64(&fields, 8), prev_rh);
        let pressure_pa = sanitize_pressure_pa(parse_opt_f64(&fields, 9), 1.0, prev_pressure);
        let ghi_w_m2 = sanitize_irradiance(parse_opt_f64(&fields, 13));
        let dni_w_m2 = sanitize_irradiance(parse_opt_f64(&fields, 14));
        let dhi_w_m2 = sanitize_irradiance(parse_opt_f64(&fields, 15));
        let wind_speed_m_s = sanitize_wind_speed(parse_opt_f64(&fields, 21), prev_wind);

        prev_db = dry_bulb_c;
        prev_rh = rel_humidity_pct;
        prev_pressure = pressure_pa;
        prev_wind = wind_speed_m_s;

        records.push(HourlyWeatherRecord {
            month,
            day,
            hour,
            dry_bulb_c,
            rel_humidity_pct,
            pressure_pa,
            ghi_w_m2,
            dni_w_m2,
            dhi_w_m2,
            wind_speed_m_s,
        });
    }

    let year = WeatherYear { site, records };
    year.validate()?;
    Ok(year)
}

struct Tmy3Columns {
    ghi: usize,
    dni: usize,
    dhi: usize,
    dry_bulb: usize,
    rh: usize,
    pressure: usize,
    pressure_scale: f64,
    wind: usize,
}

fn locate_tmy3_columns(header_fields: &[String]) -> Tmy3Columns {
    let find_col = |patterns: &[&str], default_idx: usize| -> usize {
        for (idx, col) in header_fields.iter().enumerate() {
            let lower = col.to_ascii_lowercase();
            if patterns.iter().any(|pat| lower.contains(pat)) {
                return idx;
            }
        }
        default_idx
    };

    let pressure = find_col(&["pressure"], 40);
    let pressure_scale = header_fields
        .get(pressure)
        .map(|h| {
            let lower = h.to_ascii_lowercase();
            if lower.contains("(pa)") { 1.0 } else { 100.0 }
        })
        .unwrap_or(100.0);

    Tmy3Columns {
        ghi: find_col(&["ghi"], 4),
        dni: find_col(&["dni"], 7),
        dhi: find_col(&["dhi"], 10),
        dry_bulb: find_col(&["dry-bulb", "dry_bulb", "dry bulb"], 31),
        rh: find_col(&["rhum", "rel_humidity", "relative humidity"], 37),
        pressure,
        pressure_scale,
        wind: find_col(&["wspd", "wind speed", "wind_speed"], 46),
    }
}

fn parse_tmy3_date(raw: &str) -> Result<(u8, u8), MeprError> {
    let mut parts = raw.split('/');
    let month_str = parts
        .next()
        .ok_or_else(|| MeprError::InvalidParameter(format!("invalid TMY3 date '{raw}'")))?;
    let day_str = parts
        .next()
        .ok_or_else(|| MeprError::InvalidParameter(format!("invalid TMY3 date '{raw}'")))?;
    let month = month_str
        .trim()
        .parse::<u8>()
        .map_err(|_| MeprError::InvalidParameter(format!("invalid TMY3 month in '{raw}'")))?;
    let day = day_str
        .trim()
        .parse::<u8>()
        .map_err(|_| MeprError::InvalidParameter(format!("invalid TMY3 day in '{raw}'")))?;
    Ok((month, day))
}

fn parse_tmy3_hour(raw: &str) -> Result<u8, MeprError> {
    let hour_str = raw.split(':').next().unwrap_or(raw).trim();
    let hour = hour_str
        .parse::<u8>()
        .map_err(|_| MeprError::InvalidParameter(format!("invalid TMY3 time '{raw}'")))?;
    Ok(if hour == 0 { 24 } else { hour })
}

/// Parses an NREL TMY3 CSV text payload into a validated 8760-hour [`WeatherYear`].
///
/// Expects the standard 2-line TMY3 header (station metadata line + column header line) followed
/// by 8760 comma-separated hourly records. Converts station pressure from millibars (`mbar`) to
/// Pascals (`Pa`) automatically and handles missing-value sentinels cleanly.
pub fn parse_tmy3(text: &str) -> Result<WeatherYear, MeprError> {
    let mut lines = text.lines().map(str::trim).filter(|l| !l.is_empty());
    let meta_line = lines.next().ok_or_else(|| {
        MeprError::InvalidParameter("TMY3 input is empty; missing site metadata header".to_string())
    })?;
    let header_line = lines.next().ok_or_else(|| {
        MeprError::InvalidParameter("TMY3 input missing column header line".to_string())
    })?;

    let meta_fields = split_csv_line(meta_line);
    if meta_fields.len() < 7 {
        return Err(MeprError::InvalidParameter(format!(
            "TMY3 metadata header has {} columns, expected at least 7",
            meta_fields.len()
        )));
    }

    let site = WeatherSiteMetadata {
        city: meta_fields[1].clone(),
        timezone_hours: parse_f64_field(&meta_fields, 3, "timezone_hours")?,
        latitude_deg: parse_f64_field(&meta_fields, 4, "latitude_deg")?,
        longitude_deg: parse_f64_field(&meta_fields, 5, "longitude_deg")?,
        elevation_m: parse_f64_field(&meta_fields, 6, "elevation_m")?,
    };
    site.validate()?;

    let header_fields = split_csv_line(header_line);
    let cols = locate_tmy3_columns(&header_fields);

    let default_pressure = barometric_pressure_pa(site.elevation_m);
    let mut prev_db = 15.0;
    let mut prev_rh = 50.0;
    let mut prev_pressure = default_pressure;
    let mut prev_wind = 3.0;

    let mut records = Vec::with_capacity(HOURS_PER_YEAR);
    for line in lines {
        let fields = split_csv_line(line);
        if fields.len() < 3 {
            return Err(MeprError::InvalidParameter(format!(
                "TMY3 data row has {} columns, expected date, time, and weather fields",
                fields.len()
            )));
        }

        let (month, day) = parse_tmy3_date(&fields[0])?;
        let hour = parse_tmy3_hour(&fields[1])?;

        let dry_bulb_c = sanitize_dry_bulb(parse_opt_f64(&fields, cols.dry_bulb), prev_db);
        let rel_humidity_pct = sanitize_rh(parse_opt_f64(&fields, cols.rh), prev_rh);
        let raw_pressure = parse_opt_f64(&fields, cols.pressure);
        let pressure_scale = match raw_pressure {
            Some(v) if v > 2000.0 => 1.0,
            _ => cols.pressure_scale,
        };
        let pressure_pa = sanitize_pressure_pa(raw_pressure, pressure_scale, prev_pressure);
        let ghi_w_m2 = sanitize_irradiance(parse_opt_f64(&fields, cols.ghi));
        let dni_w_m2 = sanitize_irradiance(parse_opt_f64(&fields, cols.dni));
        let dhi_w_m2 = sanitize_irradiance(parse_opt_f64(&fields, cols.dhi));
        let wind_speed_m_s = sanitize_wind_speed(parse_opt_f64(&fields, cols.wind), prev_wind);

        prev_db = dry_bulb_c;
        prev_rh = rel_humidity_pct;
        prev_pressure = pressure_pa;
        prev_wind = wind_speed_m_s;

        records.push(HourlyWeatherRecord {
            month,
            day,
            hour,
            dry_bulb_c,
            rel_humidity_pct,
            pressure_pa,
            ghi_w_m2,
            dni_w_m2,
            dhi_w_m2,
            wind_speed_m_s,
        });
    }

    let year = WeatherYear { site, records };
    year.validate()?;
    Ok(year)
}

/// Generates a deterministic 8760-hour continental climate year representative of Denver, CO
/// (ASHRAE 140 / BESTEST reference site: `39.75°N, 104.87°W, 1609 m` elevation).
///
/// Produces physically consistent seasonal and diurnal dry-bulb temperatures, high-altitude solar
/// irradiance (`GHI`, `DNI`, `DHI`), relative humidity, barometric pressure, and wind speed.
#[must_use]
pub fn synthetic_bestest_denver_weather() -> WeatherYear {
    let site = WeatherSiteMetadata {
        city: "Denver".to_string(),
        latitude_deg: 39.75,
        longitude_deg: -104.87,
        timezone_hours: -7.0,
        elevation_m: 1609.0,
    };

    let base_pressure = barometric_pressure_pa(site.elevation_m);
    let phi = site.latitude_deg.to_radians();
    let mut records = Vec::with_capacity(HOURS_PER_YEAR);

    let mut day_of_year: u16 = 0;
    for (m_idx, &days_in_month) in DAYS_PER_MONTH.iter().enumerate() {
        let month = (m_idx + 1) as u8;
        for day in 1..=days_in_month {
            day_of_year += 1;
            let d = f64::from(day_of_year);

            // Seasonal + synoptic continental temperature profile (Denver: cold winters, warm summers)
            let seasonal_mean = 10.0 - 12.8 * (2.0 * PI * (d - 15.0) / 365.0).cos();
            let synoptic =
                4.2 * (2.0 * PI * d / 11.0).sin() + 2.3 * (2.0 * PI * d / 7.0 + 0.7).cos();
            let diurnal_amp = 7.2 + 1.5 * (2.0 * PI * (d - 172.0) / 365.0).cos();

            // Deterministic cloudiness factor (Denver is sunny ~70% clear)
            let cloud_wave =
                0.5 + 0.5 * (2.0 * PI * d / 6.3 + 1.1).sin() * (2.0 * PI * d / 17.0).cos();
            let cloud_fraction = (0.45 * cloud_wave + 0.15).clamp(0.0, 0.85);

            // Solar declination (Cooper's equation)
            let decl = (23.45 * (2.0 * PI * (284.0 + d) / 365.0).sin()).to_radians();

            for hour in 1..=24_u8 {
                let h = f64::from(hour) - 0.5;
                // Peak temperature at 15:00 local time, trough at 03:00
                let diurnal = -diurnal_amp * (2.0 * PI * (h - 3.0) / 24.0).cos();
                let dry_bulb_c = seasonal_mean + synoptic + diurnal;

                // Relative humidity inversely tracks diurnal dry-bulb swing
                let rel_humidity_pct =
                    (52.0 - 1.1 * diurnal + 15.0 * cloud_fraction).clamp(15.0, 95.0);

                // Barometric pressure with gentle synoptic wave
                let pressure_pa = base_pressure + 450.0 * (2.0 * PI * d / 9.0).cos();

                // Solar altitude and clear-sky high-altitude Denver irradiance
                let omega = (15.0 * (h - 12.0)).to_radians();
                let sin_alt = phi.cos() * decl.cos() * omega.cos() + phi.sin() * decl.sin();

                let (dni_w_m2, dhi_w_m2, ghi_w_m2) = if sin_alt > 0.01 {
                    let air_mass = (1.0
                        / (sin_alt + 0.15 * (sin_alt.asin().to_degrees() + 3.885).powf(-1.253)))
                    .min(20.0);
                    let e0 = 1367.0 * (1.0 + 0.033 * (2.0 * PI * (d - 3.0) / 365.0).cos());
                    let clear_dni = e0 * (-0.145 * air_mass * 0.84).exp();
                    let clear_dhi = 0.085 * clear_dni;

                    let beam_trans = (1.0 - 0.85 * cloud_fraction).max(0.05);
                    let dni = clear_dni * beam_trans;
                    let dhi = (clear_dhi * (1.0 + 1.4 * cloud_fraction)).min(0.45 * e0 * sin_alt);
                    let ghi = dni * sin_alt + dhi;
                    (dni, dhi, ghi)
                } else {
                    (0.0, 0.0, 0.0)
                };

                let wind_speed_m_s =
                    (3.4 + 1.6 * (2.0 * PI * (h - 14.0) / 24.0).cos() + 1.2 * cloud_fraction)
                        .max(0.5);

                records.push(HourlyWeatherRecord {
                    month,
                    day,
                    hour,
                    dry_bulb_c,
                    rel_humidity_pct,
                    pressure_pa,
                    ghi_w_m2,
                    dni_w_m2,
                    dhi_w_m2,
                    wind_speed_m_s,
                });
            }
        }
    }

    WeatherYear { site, records }
}

#[cfg(test)]
mod tests {
    use super::{
        HOURS_PER_YEAR, WeatherYear, parse_epw, parse_tmy3, synthetic_bestest_denver_weather,
    };
    use crate::error::MeprError;

    fn format_epw_from_year(year: &WeatherYear, inject_sentinels_at_row0: bool) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "LOCATION,{},CO,USA,TMY3,725650,{:.2},{:.2},{:.1},{:.1}\n",
            year.site.city,
            year.site.latitude_deg,
            year.site.longitude_deg,
            year.site.timezone_hours,
            year.site.elevation_m
        ));
        out.push_str("DESIGN CONDITIONS,0\n");
        out.push_str("TYPICAL/EXTREME PERIODS,0\n");
        out.push_str("GROUND TEMPERATURES,0\n");
        out.push_str("HOLIDAYS/DAYLIGHT SAVINGS,No,0,0,0\n");
        out.push_str("COMMENTS 1,Synthetic test\n");
        out.push_str("COMMENTS 2,Generated\n");
        out.push_str("DATA PERIODS,1,1,Data,Sunday,1/1,12/31\n");

        for (idx, r) in year.records.iter().enumerate() {
            if inject_sentinels_at_row0 && idx == 0 {
                out.push_str(&format!(
                    "2000,{},{},{},60,?,99.9,99.9,999,999999,0,0,0,9999,9999,9999,0,0,0,0,0,999\n",
                    r.month, r.day, r.hour
                ));
            } else {
                out.push_str(&format!(
                    "2000,{},{},{},60,?,{:.2},0.0,{:.1},{:.0},0,0,0,{:.1},{:.1},{:.1},0,0,0,0,180,{:.2}\n",
                    r.month,
                    r.day,
                    r.hour,
                    r.dry_bulb_c,
                    r.rel_humidity_pct,
                    r.pressure_pa,
                    r.ghi_w_m2,
                    r.dni_w_m2,
                    r.dhi_w_m2,
                    r.wind_speed_m_s
                ));
            }
        }
        out
    }

    fn format_tmy3_from_year(year: &WeatherYear) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "725650,\"{}\",CO,{:.1},{:.2},{:.2},{:.1}\n",
            year.site.city,
            year.site.timezone_hours,
            year.site.latitude_deg,
            year.site.longitude_deg,
            year.site.elevation_m
        ));
        out.push_str(
            "Date (MM/DD/YYYY),Time (HH:MM),GHI (W/m^2),DNI (W/m^2),DHI (W/m^2),Dry-bulb (C),RHum (%),Pressure (mbar),Wspd (m/s)\n",
        );
        for r in &year.records {
            out.push_str(&format!(
                "{:02}/{:02}/2000,{:02}:00,{:.1},{:.1},{:.1},{:.2},{:.1},{:.1},{:.2}\n",
                r.month,
                r.day,
                r.hour,
                r.ghi_w_m2,
                r.dni_w_m2,
                r.dhi_w_m2,
                r.dry_bulb_c,
                r.rel_humidity_pct,
                r.pressure_pa / 100.0,
                r.wind_speed_m_s
            ));
        }
        out
    }

    #[test]
    fn epw_and_tmy3_parse_and_validate_8760_hours() -> Result<(), MeprError> {
        let denver = synthetic_bestest_denver_weather();
        denver.validate()?;
        assert_eq!(denver.records.len(), HOURS_PER_YEAR);
        assert_eq!(denver.site.city, "Denver");

        // EPW round-trip with missing-value sentinel handling on row 0
        let epw_text = format_epw_from_year(&denver, true);
        let parsed_epw = parse_epw(&epw_text)?;
        assert_eq!(parsed_epw.records.len(), HOURS_PER_YEAR);
        assert_eq!(parsed_epw.site.city, "Denver");
        assert!((parsed_epw.site.latitude_deg - 39.75).abs() < 1.0e-6);
        assert!((parsed_epw.records[0].dry_bulb_c - 15.0).abs() < 1.0e-6);
        assert_eq!(parsed_epw.records[0].ghi_w_m2, 0.0);
        assert!(parsed_epw.records[0].pressure_pa > 80_000.0);
        assert!(
            (parsed_epw.records[4380].dry_bulb_c - denver.records[4380].dry_bulb_c).abs() < 0.05
        );

        // TMY3 round-trip including mbar -> Pa conversion
        let tmy3_text = format_tmy3_from_year(&denver);
        let parsed_tmy3 = parse_tmy3(&tmy3_text)?;
        assert_eq!(parsed_tmy3.records.len(), HOURS_PER_YEAR);
        assert_eq!(parsed_tmy3.site.city, "Denver");
        assert!((parsed_tmy3.site.longitude_deg - (-104.87)).abs() < 1.0e-6);
        assert!(
            (parsed_tmy3.records[4380].pressure_pa - denver.records[4380].pressure_pa).abs() < 15.0
        );
        assert!((parsed_tmy3.records[4380].ghi_w_m2 - denver.records[4380].ghi_w_m2).abs() < 0.2);

        // Reject truncated weather files (< 8760 rows)
        let short_epw = epw_text.lines().take(20).collect::<Vec<_>>().join("\n");
        assert!(matches!(
            parse_epw(&short_epw),
            Err(MeprError::InvalidParameter(_))
        ));
        let short_tmy3 = tmy3_text.lines().take(20).collect::<Vec<_>>().join("\n");
        assert!(matches!(
            parse_tmy3(&short_tmy3),
            Err(MeprError::InvalidParameter(_))
        ));

        Ok(())
    }
}
