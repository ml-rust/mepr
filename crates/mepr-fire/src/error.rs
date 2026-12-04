//! Error types and scalar validation helpers for `mepr-fire`.

use mepr_core::MeprError;
use mepr_fluid::FluidError;
use thiserror::Error;

/// Result alias for `mepr-fire` operations.
pub type Result<T> = std::result::Result<T, FireError>;

/// Errors returned while loading hazard packs, checking sprinkler inputs, or solving hydraulics.
#[derive(Debug, Error)]
pub enum FireError {
    /// Error propagated from `mepr-core`.
    #[error(transparent)]
    Core(#[from] MeprError),
    /// Error propagated from `mepr-fluid` or `numr`.
    #[error(transparent)]
    Fluid(#[from] FluidError),
    /// Sprinkler system, hazard class, or solver config parameter is invalid or non-finite.
    #[error("invalid input: {0}")]
    InvalidInput(String),
    /// Coupled emitter or supply-head solver did not converge within its iteration limit.
    #[error("solver did not converge: {0}")]
    DidNotConverge(String),
    /// Available water supply head or pressure is insufficient for the required demand.
    #[error("insufficient pressure: {0}")]
    InsufficientPressure(String),
    /// JSON serialization or deserialization error.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<numr::error::Error> for FireError {
    fn from(err: numr::error::Error) -> Self {
        Self::Fluid(FluidError::Numr(err))
    }
}

pub(crate) fn check_finite(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() {
        return Err(FireError::InvalidInput(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_positive(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FireError::InvalidInput(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_negative(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(FireError::InvalidInput(format!(
            "{field} must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_empty(value: &str, field: &str) -> Result<()> {
    if value.trim().is_empty() {
        return Err(FireError::InvalidInput(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use mepr_core::MeprError;
    use mepr_fluid::FluidError;

    use super::{
        FireError, Result, check_finite, check_non_empty, check_non_negative, check_positive,
    };

    #[test]
    fn error_conversions_and_validation_helpers() -> Result<()> {
        let core_err: FireError = MeprError::InvalidParameter("bad fluid".to_string()).into();
        assert!(matches!(core_err, FireError::Core(_)));

        let fluid_err: FireError = FluidError::NoFixedHeadNode.into();
        assert!(matches!(fluid_err, FireError::Fluid(_)));

        let bad_json: std::result::Result<u32, serde_json::Error> = serde_json::from_str("{bad");
        assert!(matches!(
            bad_json.map_err(FireError::from),
            Err(FireError::Json(_))
        ));

        check_finite(0.0, "x")?;
        check_positive(1.0, "x")?;
        check_non_negative(0.0, "x")?;
        check_non_empty("oh1", "id")?;

        assert!(matches!(
            check_finite(f64::NAN, "x"),
            Err(FireError::InvalidInput(_))
        ));
        assert!(matches!(
            check_positive(0.0, "x"),
            Err(FireError::InvalidInput(_))
        ));
        assert!(matches!(
            check_non_negative(-0.5, "x"),
            Err(FireError::InvalidInput(_))
        ));
        assert!(matches!(
            check_non_empty("   ", "id"),
            Err(FireError::InvalidInput(_))
        ));
        Ok(())
    }
}
