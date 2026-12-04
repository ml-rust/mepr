//! Error types and parameter validation helpers for `mepr-core`.

use thiserror::Error;

/// Errors returned while validating inputs, computing psychrometric or fluid states,
/// solving iterative equations, or parsing JSON design packs.
#[derive(Debug, Error)]
pub enum MeprError {
    /// A physical, fluid, geometric, or design-pack parameter is invalid or non-finite.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// A finite value falls outside the valid correlation or physical domain.
    #[error("value out of range: {0}")]
    OutOfRange(String),
    /// An iterative root-finding or network solver failed to converge.
    #[error("convergence failed: {0}")]
    ConvergenceFailed(String),
    /// Referenced node identifier does not exist in the network.
    #[error("node not found: {0}")]
    NodeNotFound(u32),
    /// JSON serialization or deserialization failed.
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
}

pub(crate) fn check_finite(value: f64, field: &str) -> Result<(), MeprError> {
    if !value.is_finite() {
        return Err(MeprError::InvalidParameter(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_positive(value: f64, field: &str) -> Result<(), MeprError> {
    if !value.is_finite() || value <= 0.0 {
        return Err(MeprError::InvalidParameter(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_negative(value: f64, field: &str) -> Result<(), MeprError> {
    if !value.is_finite() || value < 0.0 {
        return Err(MeprError::InvalidParameter(format!(
            "{field} must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_range(value: f64, min: f64, max: f64, field: &str) -> Result<(), MeprError> {
    check_finite(value, field)?;
    if !(min..=max).contains(&value) {
        return Err(MeprError::OutOfRange(format!(
            "{field} must be within [{min}, {max}], got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_empty(value: &str, field: &str) -> Result<(), MeprError> {
    if value.trim().is_empty() {
        return Err(MeprError::InvalidParameter(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        MeprError, check_finite, check_non_empty, check_non_negative, check_positive, check_range,
    };

    #[test]
    fn error_variants_format_and_convert_json() {
        let errs = [
            MeprError::InvalidParameter("bad pressure".to_string()),
            MeprError::OutOfRange("temperature out of bounds".to_string()),
            MeprError::ConvergenceFailed("wet-bulb solver stalled".to_string()),
            MeprError::NodeNotFound(42),
        ];
        for err in &errs {
            assert!(!err.to_string().is_empty());
        }

        let json_res: Result<u32, serde_json::Error> = serde_json::from_str("not-json");
        assert!(matches!(
            json_res.map_err(MeprError::from),
            Err(MeprError::Json(_))
        ));
    }

    #[test]
    fn validation_helpers_enforce_bounds() -> Result<(), MeprError> {
        check_finite(0.0, "x")?;
        check_positive(1.0, "x")?;
        check_non_negative(0.0, "x")?;
        check_range(0.5, 0.0, 1.0, "rh")?;
        check_non_empty("baseline", "id")?;

        assert!(matches!(
            check_finite(f64::NAN, "x"),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            check_positive(0.0, "x"),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            check_non_negative(-0.1, "x"),
            Err(MeprError::InvalidParameter(_))
        ));
        assert!(matches!(
            check_range(1.2, 0.0, 1.0, "rh"),
            Err(MeprError::OutOfRange(_))
        ));
        assert!(matches!(
            check_non_empty("   ", "id"),
            Err(MeprError::InvalidParameter(_))
        ));
        Ok(())
    }
}
