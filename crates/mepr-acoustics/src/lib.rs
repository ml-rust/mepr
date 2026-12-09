//! ISO 3382-1/2 octave-band room acoustics solver and IEC 60268-16 Speech Transmission Index (STI).

#![forbid(unsafe_code)]

pub mod iso3382;

pub use iso3382::{
    AcousticSurface, AcousticsError, BandAcousticsResult, OCTAVE_BANDS_HZ, Result,
    RoomAcousticsInput, RoomAcousticsResult, STI_MODULATION_FREQS_HZ, SpeechIntelligibilityRating,
    SurfaceAxis, analyze_room_acoustics, clarity_c80_db, critical_distance_m, early_decay_time_s,
    iec_60268_16_mti,
};
