//! ISO 3382-1/2 octave-band room acoustics and IEC 60268-16 Speech Transmission Index (STI).

use std::f64::consts::{LN_10, PI};

use mepr_core::MeprError;
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Standard ISO 3382 six octave-band center frequencies in Hz.
pub const OCTAVE_BANDS_HZ: [u32; 6] = [125, 250, 500, 1000, 2000, 4000];

/// Standard IEC 60268-16 modulation frequencies in Hz (one-third octave steps, 0.63 to 12.5 Hz).
pub const STI_MODULATION_FREQS_HZ: [f64; 14] = [
    0.63, 0.80, 1.00, 1.25, 1.60, 2.00, 2.50, 3.15, 4.00, 5.00, 6.30, 8.00, 10.0, 12.5,
];

/// Sabine constant `24 * ln(10) / c` at 20 C (`c = 343.2 m/s`), rounded to the ISO 3382 value.
const SABINE_CONSTANT: f64 = 0.161;

/// Exponential decay constant for a 60 dB drop (`6 * ln(10)`).
const DECAY_60DB_CONSTANT: f64 = 6.0 * LN_10;

/// IEC 60268-16 modulation transfer function decay constant.
const IEC_MTF_DECAY_CONSTANT: f64 = 13.8;

/// Normalized IEC 60268-16 octave-band weighting factors across 125 Hz through 4000 Hz.
///
/// Derived from standard male weighting factors `[0.13, 0.14, 0.11, 0.12, 0.19, 0.17]`
/// (sum = `0.86`) normalized to sum to `1.0`.
const STI_BAND_WEIGHTS: [f64; 6] = [
    0.13 / 0.86,
    0.14 / 0.86,
    0.11 / 0.86,
    0.12 / 0.86,
    0.19 / 0.86,
    0.17 / 0.86,
];

/// Upper bound on clarity `C80` in dB when reverberation time approaches zero (anechoic limit).
const ANECHOIC_C80_DB: f64 = 60.0;

/// Result alias for `mepr-acoustics` operations.
pub type Result<T> = std::result::Result<T, AcousticsError>;

/// Errors returned while checking inputs or computing room acoustics metrics.
#[derive(Debug, Error)]
pub enum AcousticsError {
    /// Error propagated from `mepr-core`.
    #[error(transparent)]
    Core(#[from] MeprError),
    /// Room geometry, surface absorption, or acoustic source parameter is invalid.
    #[error("invalid acoustic input: {0}")]
    InvalidInput(String),
}

/// Orthogonal room axis for Fitzroy non-uniform absorption reverberation time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SurfaceAxis {
    /// Surfaces perpendicular to the X axis (for example, east and west walls).
    X,
    /// Surfaces perpendicular to the Y axis (for example, north and south walls).
    Y,
    /// Surfaces perpendicular to the Z axis (for example, floor and ceiling).
    Z,
}

/// Room boundary surface with area, octave-band absorption coefficients, and axis orientation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcousticSurface {
    /// Human-readable surface identifier.
    pub name: String,
    /// Surface area in square meters (`> 0`).
    pub area_m2: f64,
    /// Random-incidence sound absorption coefficients (`0.0..=1.0`) for [`OCTAVE_BANDS_HZ`].
    pub absorption_alpha: [f64; 6],
    /// Orthogonal room axis used by the Fitzroy reverberation formula.
    pub axis: SurfaceAxis,
}

/// Complete octave-band room acoustics problem specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoomAcousticsInput {
    /// Enclosed room air volume in cubic meters (`> 0`).
    pub volume_m3: f64,
    /// Bounding room surfaces with areas, absorption spectra, and axis orientations.
    pub surfaces: Vec<AcousticSurface>,
    /// Air sound energy attenuation coefficient `m` in `m^-1` for [`OCTAVE_BANDS_HZ`] (`>= 0`).
    pub air_absorption_m: [f64; 6],
    /// Ambient background noise sound pressure level in dB for [`OCTAVE_BANDS_HZ`].
    pub background_noise_db: [f64; 6],
    /// Speech or sound source sound power level `L_w` in dB re `1e-12 W` for [`OCTAVE_BANDS_HZ`].
    pub source_power_db: [f64; 6],
    /// Source-to-listener distance in meters (`> 0`).
    pub listener_distance_m: f64,
}

/// Single octave-band ISO 3382-1/2 and IEC 60268-16 room acoustics results.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct BandAcousticsResult {
    /// Octave-band center frequency in Hz.
    pub band_hz: u32,
    /// Sabine reverberation time `RT60` in seconds.
    pub sabine_rt60_s: f64,
    /// Eyring-Norris reverberation time `RT60` in seconds.
    pub eyring_rt60_s: f64,
    /// Fitzroy three-axis reverberation time `RT60` in seconds.
    pub fitzroy_rt60_s: f64,
    /// Early Decay Time `EDT` in seconds derived from direct plus exponential reverberant decay.
    pub edt_s: f64,
    /// Musical clarity index `C80` in dB (early 0-80 ms to late 80 ms-infinity energy ratio).
    pub c80_db: f64,
    /// Band Modulation Transfer Index (`MTI`, in `0.0..=1.0`) for IEC 60268-16 STI.
    pub mtf_sti_band: f64,
}

/// IEC 60268-16 qualitative speech intelligibility rating derived from STI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum SpeechIntelligibilityRating {
    /// `STI < 0.30`.
    Bad,
    /// `0.30 <= STI < 0.45`.
    Poor,
    /// `0.45 <= STI < 0.60`.
    Fair,
    /// `0.60 <= STI < 0.75`.
    Good,
    /// `STI >= 0.75`.
    Excellent,
}

impl SpeechIntelligibilityRating {
    /// Classifies an IEC 60268-16 STI value (`0.0..=1.0`) into its standard rating band.
    #[must_use]
    pub fn from_sti(sti: f64) -> Self {
        if sti < 0.30 {
            Self::Bad
        } else if sti < 0.45 {
            Self::Poor
        } else if sti < 0.60 {
            Self::Fair
        } else if sti < 0.75 {
            Self::Good
        } else {
            Self::Excellent
        }
    }
}

/// Full six-band ISO 3382-1/2 room acoustics and IEC 60268-16 STI summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoomAcousticsResult {
    /// Per-band acoustic metrics for [`OCTAVE_BANDS_HZ`].
    pub bands: [BandAcousticsResult; 6],
    /// Mid-frequency reverberation time in seconds (arithmetic mean of 500 Hz and 1000 Hz Eyring `RT60`).
    pub mid_freq_rt60_s: f64,
    /// Weighted IEC 60268-16 Speech Transmission Index (`0.0..=1.0`).
    pub sti: f64,
    /// Qualitative speech intelligibility rating corresponding to `sti`.
    pub speech_rating: SpeechIntelligibilityRating,
}

/// Computes ISO 3382-1/2 octave-band reverberation times, EDT, C80, and IEC 60268-16 STI.
///
/// # Errors
/// Returns [`AcousticsError::InvalidInput`] if geometry, surface areas, absorption coefficients,
/// air attenuation, or acoustic levels are non-finite or out of physical bounds, or if a band or
/// populated Fitzroy axis has zero total absorption.
pub fn analyze_room_acoustics(input: &RoomAcousticsInput) -> Result<RoomAcousticsResult> {
    validate_input(input)?;

    let volume = input.volume_m3;
    let total_area: f64 = input.surfaces.iter().map(|s| s.area_m2).sum();

    let mut axis_area = [0.0_f64; 3];
    for surface in &input.surfaces {
        axis_area[axis_index(surface.axis)] += surface.area_m2;
    }

    let mut bands = [BandAcousticsResult::default(); 6];
    let mut weighted_sti = 0.0_f64;

    for (band_idx, &band_hz) in OCTAVE_BANDS_HZ.iter().enumerate() {
        let air_m = input.air_absorption_m[band_idx];
        let air_term = 4.0 * air_m * volume;

        let mut total_absorption = 0.0_f64;
        let mut axis_absorption = [0.0_f64; 3];
        for surface in &input.surfaces {
            let abs = surface.area_m2 * surface.absorption_alpha[band_idx];
            total_absorption += abs;
            axis_absorption[axis_index(surface.axis)] += abs;
        }

        let sabine_denom = total_absorption + air_term;
        if sabine_denom <= 0.0 {
            return Err(AcousticsError::InvalidInput(format!(
                "band {band_hz} Hz has zero total absorption (surface + air)"
            )));
        }

        let sabine_rt60_s = SABINE_CONSTANT * volume / sabine_denom;

        let alpha_bar = total_absorption / total_area;
        let eyring_rt60_s = eyring_rt60(volume, total_area, alpha_bar, air_m)?;

        let fitzroy_rt60_s = fitzroy_rt60(
            volume,
            total_area,
            axis_area,
            axis_absorption,
            air_m,
            band_hz,
        )?;

        let rt60_ref = eyring_rt60_s;
        let edt_s = early_decay_time_s(volume, rt60_ref, input.listener_distance_m);
        let c80_db = clarity_c80_db(volume, rt60_ref, input.listener_distance_m);

        let snr_db = listener_snr_db(
            input.source_power_db[band_idx],
            input.background_noise_db[band_idx],
            input.listener_distance_m,
            total_area,
            total_absorption + air_term,
        );
        let mtf_sti_band = iec_60268_16_mti(rt60_ref, snr_db);

        bands[band_idx] = BandAcousticsResult {
            band_hz,
            sabine_rt60_s,
            eyring_rt60_s,
            fitzroy_rt60_s,
            edt_s,
            c80_db,
            mtf_sti_band,
        };

        weighted_sti += STI_BAND_WEIGHTS[band_idx] * mtf_sti_band;
    }

    let mid_freq_rt60_s = 0.5 * (bands[2].eyring_rt60_s + bands[3].eyring_rt60_s);
    let sti = weighted_sti.clamp(0.0, 1.0);
    let speech_rating = SpeechIntelligibilityRating::from_sti(sti);

    Ok(RoomAcousticsResult {
        bands,
        mid_freq_rt60_s,
        sti,
        speech_rating,
    })
}

/// Computes the critical distance `r_d = 0.057 * sqrt(V / RT60)` in meters for an omnidirectional
/// source (`Q = 1`).
///
/// Returns `f64::INFINITY` when `rt60_s <= 0.0` (anechoic limit).
#[must_use]
pub fn critical_distance_m(volume_m3: f64, rt60_s: f64) -> f64 {
    if rt60_s <= 0.0 {
        return f64::INFINITY;
    }
    0.057 * (volume_m3 / rt60_s).sqrt()
}

/// Computes Early Decay Time `EDT` in seconds from exponential reverberant decay plus direct sound.
#[must_use]
pub fn early_decay_time_s(volume_m3: f64, rt60_s: f64, listener_distance_m: f64) -> f64 {
    if rt60_s <= 0.0 {
        return 0.0;
    }
    let r_d = critical_distance_m(volume_m3, rt60_s);
    let direct_to_reverb = (r_d / listener_distance_m).powi(2);
    let initial_drop_fraction = (1.0 + direct_to_reverb).log10();
    rt60_s * (1.0 - initial_drop_fraction).max(0.0)
}

/// Computes musical clarity `C80` in dB from exponential decay and direct-to-reverberant ratio.
#[must_use]
pub fn clarity_c80_db(volume_m3: f64, rt60_s: f64, listener_distance_m: f64) -> f64 {
    if rt60_s <= 1.0e-6 {
        return ANECHOIC_C80_DB;
    }
    let r_d = critical_distance_m(volume_m3, rt60_s);
    let direct_to_reverb = (r_d / listener_distance_m).powi(2);
    let exponent = 0.08 * DECAY_60DB_CONSTANT / rt60_s;
    let late_energy = (-exponent).exp();
    if late_energy <= 1.0e-12 {
        return ANECHOIC_C80_DB;
    }
    let early_energy = direct_to_reverb + (1.0 - late_energy);
    (10.0 * (early_energy / late_energy).log10()).min(ANECHOIC_C80_DB)
}

/// Computes the IEC 60268-16 octave-band Modulation Transfer Index (`MTI`, in `0.0..=1.0`) from
/// reverberation time `rt60_s` and band signal-to-noise ratio `snr_db`.
#[must_use]
pub fn iec_60268_16_mti(rt60_s: f64, snr_db: f64) -> f64 {
    let snr_factor = 1.0 / (1.0 + 10.0_f64.powf(-snr_db / 10.0));
    let mut ti_sum = 0.0_f64;

    for &mod_freq in &STI_MODULATION_FREQS_HZ {
        let rev_term = 2.0 * PI * mod_freq * rt60_s / IEC_MTF_DECAY_CONSTANT;
        let m_rev = 1.0 / (1.0 + rev_term * rev_term).sqrt();
        let m = (m_rev * snr_factor).clamp(1.0e-9, 1.0 - 1.0e-9);
        let snr_apparent_db = 10.0 * (m / (1.0 - m)).log10();
        let ti = (snr_apparent_db.clamp(-15.0, 15.0) + 15.0) / 30.0;
        ti_sum += ti;
    }

    ti_sum / (STI_MODULATION_FREQS_HZ.len() as f64)
}

fn eyring_rt60(volume: f64, total_area: f64, alpha_bar: f64, air_m: f64) -> Result<f64> {
    if alpha_bar >= 1.0 - 1.0e-12 {
        return Ok(0.0);
    }
    let denom = -total_area * (1.0 - alpha_bar).ln() + 4.0 * air_m * volume;
    if denom <= 0.0 {
        return Err(AcousticsError::InvalidInput(
            "Eyring denominator must be > 0".to_string(),
        ));
    }
    Ok(SABINE_CONSTANT * volume / denom)
}

fn fitzroy_rt60(
    volume: f64,
    total_area: f64,
    axis_area: [f64; 3],
    axis_absorption: [f64; 3],
    air_m: f64,
    band_hz: u32,
) -> Result<f64> {
    let air_per_area = 4.0 * air_m * volume / total_area;
    let mut sum_terms = 0.0_f64;

    for (idx, (&s_k, &a_k)) in axis_area.iter().zip(axis_absorption.iter()).enumerate() {
        if s_k <= 0.0 {
            continue;
        }
        let alpha_k = a_k / s_k;
        if alpha_k >= 1.0 - 1.0e-12 {
            continue;
        }
        let denom = -(1.0 - alpha_k).ln() + air_per_area;
        if denom <= 0.0 {
            let axis_name = match idx {
                0 => "X",
                1 => "Y",
                _ => "Z",
            };
            return Err(AcousticsError::InvalidInput(format!(
                "Fitzroy axis {axis_name} in band {band_hz} Hz has zero absorption"
            )));
        }
        sum_terms += s_k / denom;
    }

    Ok((SABINE_CONSTANT * volume / (total_area * total_area)) * sum_terms)
}

fn listener_snr_db(
    source_power_db: f64,
    background_noise_db: f64,
    listener_distance_m: f64,
    total_area: f64,
    total_effective_absorption: f64,
) -> f64 {
    let direct_term = 1.0 / (4.0 * PI * listener_distance_m * listener_distance_m);
    let alpha_eff = (total_effective_absorption / total_area).clamp(0.0, 1.0);
    let reverb_term = if alpha_eff >= 1.0 - 1.0e-12 {
        0.0
    } else {
        let room_constant = total_area * alpha_eff / (1.0 - alpha_eff);
        4.0 / room_constant
    };
    let speech_spl_db = source_power_db + 10.0 * (direct_term + reverb_term).log10();
    speech_spl_db - background_noise_db
}

fn axis_index(axis: SurfaceAxis) -> usize {
    match axis {
        SurfaceAxis::X => 0,
        SurfaceAxis::Y => 1,
        SurfaceAxis::Z => 2,
    }
}

fn validate_input(input: &RoomAcousticsInput) -> Result<()> {
    check_positive(input.volume_m3, "volume_m3")?;
    check_positive(input.listener_distance_m, "listener_distance_m")?;

    if input.surfaces.is_empty() {
        return Err(AcousticsError::InvalidInput(
            "surfaces must not be empty".to_string(),
        ));
    }

    for (idx, surface) in input.surfaces.iter().enumerate() {
        if surface.name.trim().is_empty() {
            return Err(AcousticsError::InvalidInput(format!(
                "surfaces[{idx}].name must not be empty"
            )));
        }
        check_positive(surface.area_m2, &format!("surfaces[{idx}].area_m2"))?;
        for (band_idx, &alpha) in surface.absorption_alpha.iter().enumerate() {
            if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
                let band_hz = OCTAVE_BANDS_HZ[band_idx];
                return Err(AcousticsError::InvalidInput(format!(
                    "surfaces[{idx}].absorption_alpha[{band_idx}] ({band_hz} Hz) must be in [0, 1], got {alpha}"
                )));
            }
        }
    }

    for (band_idx, &band_hz) in OCTAVE_BANDS_HZ.iter().enumerate() {
        let air_m = input.air_absorption_m[band_idx];
        if !air_m.is_finite() || air_m < 0.0 {
            return Err(AcousticsError::InvalidInput(format!(
                "air_absorption_m[{band_idx}] ({band_hz} Hz) must be finite and >= 0, got {air_m}"
            )));
        }
        if !input.background_noise_db[band_idx].is_finite() {
            return Err(AcousticsError::InvalidInput(format!(
                "background_noise_db[{band_idx}] ({band_hz} Hz) must be finite"
            )));
        }
        if !input.source_power_db[band_idx].is_finite() {
            return Err(AcousticsError::InvalidInput(format!(
                "source_power_db[{band_idx}] ({band_hz} Hz) must be finite"
            )));
        }
    }

    Ok(())
}

fn check_positive(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(AcousticsError::InvalidInput(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        AcousticSurface, AcousticsError, OCTAVE_BANDS_HZ, Result, RoomAcousticsInput,
        SpeechIntelligibilityRating, SurfaceAxis, analyze_room_acoustics, clarity_c80_db,
        critical_distance_m, early_decay_time_s,
    };

    #[allow(clippy::too_many_arguments)]
    fn rectangular_room(
        length_m: f64,
        width_m: f64,
        height_m: f64,
        alpha_x: [f64; 6],
        alpha_y: [f64; 6],
        alpha_floor: [f64; 6],
        alpha_ceiling: [f64; 6],
        air_absorption_m: [f64; 6],
    ) -> RoomAcousticsInput {
        RoomAcousticsInput {
            volume_m3: length_m * width_m * height_m,
            surfaces: vec![
                AcousticSurface {
                    name: "walls_x".to_string(),
                    area_m2: 2.0 * width_m * height_m,
                    absorption_alpha: alpha_x,
                    axis: SurfaceAxis::X,
                },
                AcousticSurface {
                    name: "walls_y".to_string(),
                    area_m2: 2.0 * length_m * height_m,
                    absorption_alpha: alpha_y,
                    axis: SurfaceAxis::Y,
                },
                AcousticSurface {
                    name: "floor".to_string(),
                    area_m2: length_m * width_m,
                    absorption_alpha: alpha_floor,
                    axis: SurfaceAxis::Z,
                },
                AcousticSurface {
                    name: "ceiling".to_string(),
                    area_m2: length_m * width_m,
                    absorption_alpha: alpha_ceiling,
                    axis: SurfaceAxis::Z,
                },
            ],
            air_absorption_m,
            background_noise_db: [42.0, 38.0, 35.0, 33.0, 31.0, 30.0],
            source_power_db: [72.0, 75.0, 76.0, 74.0, 70.0, 66.0],
            listener_distance_m: 4.0,
        }
    }

    fn assert_rel_err_below(actual: f64, expected: f64, max_rel_err: f64) {
        let rel_err = (actual - expected).abs() / expected.abs().max(1.0e-12);
        assert!(
            rel_err < max_rel_err,
            "actual {actual} differs from expected {expected} by {:.4}% (limit {:.4}%)",
            rel_err * 100.0,
            max_rel_err * 100.0,
        );
    }

    #[test]
    fn analytical_sabine_and_eyring_parity() -> Result<()> {
        // 10 m x 8 m x 4 m room: V = 320 m^3, S = 2*(80 + 40 + 32) = 304 m^2.
        let alpha = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35];
        let air_m = [0.0, 0.0, 0.0005, 0.001, 0.0025, 0.007];
        let input = rectangular_room(10.0, 8.0, 4.0, alpha, alpha, alpha, alpha, air_m);
        let result = analyze_room_acoustics(&input)?;

        let v = 320.0_f64;
        let s = 304.0_f64;

        for (i, band) in result.bands.iter().enumerate() {
            assert_eq!(band.band_hz, OCTAVE_BANDS_HZ[i]);
            let a = s * alpha[i];
            let expected_sabine = 0.161 * v / (a + 4.0 * air_m[i] * v);
            let expected_eyring = 0.161 * v / (-s * (1.0 - alpha[i]).ln() + 4.0 * air_m[i] * v);

            assert_rel_err_below(band.sabine_rt60_s, expected_sabine, 0.005);
            assert_rel_err_below(band.eyring_rt60_s, expected_eyring, 0.005);
            // Uniform absorption across X, Y, Z: Fitzroy reduces identically to Eyring.
            assert_rel_err_below(band.fitzroy_rt60_s, expected_eyring, 0.005);
            // Eyring is always strictly less than Sabine for 0 < alpha < 1.
            assert!(band.eyring_rt60_s < band.sabine_rt60_s);
        }

        let expected_mid = 0.5 * (result.bands[2].eyring_rt60_s + result.bands[3].eyring_rt60_s);
        assert_rel_err_below(result.mid_freq_rt60_s, expected_mid, 1.0e-9);
        Ok(())
    }

    #[test]
    fn analytical_fitzroy_non_uniform_absorption_parity() -> Result<()> {
        // 12 m x 10 m x 3 m open-plan office with highly absorptive ceiling and reflective walls.
        // V = 360 m^3, S_x = 60 m^2, S_y = 72 m^2, S_z = 240 m^2, S = 372 m^2.
        let alpha_x = [0.05; 6];
        let alpha_y = [0.08; 6];
        let alpha_floor = [0.15; 6];
        let alpha_ceiling = [0.85; 6];
        let input = rectangular_room(
            12.0,
            10.0,
            3.0,
            alpha_x,
            alpha_y,
            alpha_floor,
            alpha_ceiling,
            [0.0; 6],
        );
        let result = analyze_room_acoustics(&input)?;

        let v = 360.0_f64;
        let s_x = 60.0_f64;
        let s_y = 72.0_f64;
        let s_z = 240.0_f64;
        let s = s_x + s_y + s_z;
        let alpha_z = 0.5 * (0.15 + 0.85);
        let expected_fitzroy = (0.161 * v / (s * s))
            * (s_x / (-(1.0 - 0.05_f64).ln())
                + s_y / (-(1.0 - 0.08_f64).ln())
                + s_z / (-(1.0_f64 - alpha_z).ln()));

        for band in &result.bands {
            assert_rel_err_below(band.fitzroy_rt60_s, expected_fitzroy, 0.005);
            // Non-uniform absorption produces longer Fitzroy RT60 than Eyring.
            assert!(band.fitzroy_rt60_s > band.eyring_rt60_s);
        }
        Ok(())
    }

    #[test]
    fn clarity_c80_and_edt_analytical_limits() {
        let volume = 500.0;
        let rt60 = 1.5;

        // Far-field diffuse limit: r >> r_d => C80 = 10 * log10(exp(0.08 * 6 * ln(10) / T) - 1).
        let c80_far = clarity_c80_db(volume, rt60, 1.0e5);
        let expected_c80_far =
            10.0 * ((0.08 * 6.0 * std::f64::consts::LN_10 / rt60).exp() - 1.0).log10();
        assert_rel_err_below(c80_far, expected_c80_far, 0.005);

        let edt_far = early_decay_time_s(volume, rt60, 1.0e5);
        assert_rel_err_below(edt_far, rt60, 0.005);

        // At critical distance r = r_d, direct energy equals reverberant energy.
        let r_d = critical_distance_m(volume, rt60);
        let edt_at_rd = early_decay_time_s(volume, rt60, r_d);
        let expected_edt_at_rd = rt60 * (1.0 - 2.0_f64.log10());
        assert_rel_err_below(edt_at_rd, expected_edt_at_rd, 0.005);

        // Moving closer to the source increases C80 and decreases EDT.
        let c80_near = clarity_c80_db(volume, rt60, r_d);
        assert!(c80_near > c80_far);
        assert!(edt_at_rd < edt_far);
    }

    #[test]
    fn adding_acoustic_ceiling_panels_monotonically_improves_sti() -> Result<()> {
        let ceiling_alphas = [0.05, 0.25, 0.50, 0.75, 0.90];
        let mut prev_sti = 0.0_f64;
        let mut prev_rt60 = f64::INFINITY;
        let mut prev_c80 = f64::NEG_INFINITY;

        for &alpha_ceil in &ceiling_alphas {
            let input = rectangular_room(
                9.0,
                7.0,
                3.2,
                [0.08; 6],
                [0.08; 6],
                [0.12; 6],
                [alpha_ceil; 6],
                [0.0, 0.0, 0.0005, 0.001, 0.0025, 0.007],
            );
            let res = analyze_room_acoustics(&input)?;

            assert!(
                res.mid_freq_rt60_s < prev_rt60,
                "mid-frequency RT60 must decrease as ceiling absorption rises (alpha={alpha_ceil})"
            );
            assert!(
                res.sti > prev_sti,
                "STI must increase monotonically as ceiling absorption rises (alpha={alpha_ceil}: {} <= {prev_sti})",
                res.sti
            );
            assert!(
                res.bands[3].c80_db > prev_c80,
                "1 kHz C80 must increase as ceiling absorption rises (alpha={alpha_ceil})"
            );

            prev_rt60 = res.mid_freq_rt60_s;
            prev_sti = res.sti;
            prev_c80 = res.bands[3].c80_db;
        }
        Ok(())
    }

    #[test]
    fn speech_intelligibility_rating_bands() {
        assert_eq!(
            SpeechIntelligibilityRating::from_sti(0.20),
            SpeechIntelligibilityRating::Bad
        );
        assert_eq!(
            SpeechIntelligibilityRating::from_sti(0.35),
            SpeechIntelligibilityRating::Poor
        );
        assert_eq!(
            SpeechIntelligibilityRating::from_sti(0.52),
            SpeechIntelligibilityRating::Fair
        );
        assert_eq!(
            SpeechIntelligibilityRating::from_sti(0.68),
            SpeechIntelligibilityRating::Good
        );
        assert_eq!(
            SpeechIntelligibilityRating::from_sti(0.82),
            SpeechIntelligibilityRating::Excellent
        );
    }

    #[test]
    fn rejects_invalid_inputs() {
        let mut bad_vol = rectangular_room(
            8.0, 6.0, 3.0, [0.2; 6], [0.2; 6], [0.2; 6], [0.2; 6], [0.0; 6],
        );
        bad_vol.volume_m3 = 0.0;
        assert!(matches!(
            analyze_room_acoustics(&bad_vol),
            Err(AcousticsError::InvalidInput(_))
        ));

        let mut bad_alpha = rectangular_room(
            8.0, 6.0, 3.0, [1.2; 6], [0.2; 6], [0.2; 6], [0.2; 6], [0.0; 6],
        );
        assert!(matches!(
            analyze_room_acoustics(&bad_alpha),
            Err(AcousticsError::InvalidInput(_))
        ));
        bad_alpha.surfaces.clear();
        assert!(matches!(
            analyze_room_acoustics(&bad_alpha),
            Err(AcousticsError::InvalidInput(_))
        ));

        let zero_axis_abs = rectangular_room(
            8.0, 6.0, 3.0, [0.0; 6], [0.2; 6], [0.2; 6], [0.2; 6], [0.0; 6],
        );
        assert!(matches!(
            analyze_room_acoustics(&zero_axis_abs),
            Err(AcousticsError::InvalidInput(_))
        ));
    }
}
