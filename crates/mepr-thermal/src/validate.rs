//! Shared parameter validation helpers for `mepr-thermal`.

use mepr_core::MeprError;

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

pub(crate) fn check_unit_interval(value: f64, field: &str) -> Result<(), MeprError> {
    check_range(value, 0.0, 1.0, field)
}

pub(crate) fn check_non_empty(value: &str, field: &str) -> Result<(), MeprError> {
    if value.trim().is_empty() {
        return Err(MeprError::InvalidParameter(format!(
            "{field} must not be empty"
        )));
    }
    Ok(())
}
