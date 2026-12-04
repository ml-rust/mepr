//! Error types and scalar validation helpers for `mepr-fluid`.

use mepr_core::MeprError;
use numr::dtype::DType;
use thiserror::Error;

use crate::network::{LinkId, NodeId};

/// Result alias for `mepr-fluid` operations.
pub type Result<T> = std::result::Result<T, FluidError>;

/// Errors returned by network validation, hydraulic friction models, duct sizing, and GGA solvers.
#[derive(Debug, Error)]
pub enum FluidError {
    /// Error propagated from `mepr-core`.
    #[error(transparent)]
    Core(#[from] MeprError),
    /// Error returned by the `numr` tensor runtime or linear algebra backend.
    #[error("numr runtime error: {0}")]
    Numr(#[from] numr::error::Error),
    /// Physical, geometric, or solver configuration parameter is invalid or non-finite.
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
    /// Finite value falls outside the valid correlation or physical domain.
    #[error("value out of range: {0}")]
    OutOfRange(String),
    /// Network already contains a node with this identifier.
    #[error("duplicate node id: {0}")]
    DuplicateNode(NodeId),
    /// Network already contains a link with this identifier.
    #[error("duplicate link id: {0}")]
    DuplicateLink(LinkId),
    /// Referenced node identifier does not exist in the network.
    #[error("unknown node id: {0}")]
    UnknownNode(NodeId),
    /// Referenced link identifier does not exist in the network.
    #[error("unknown link id: {0}")]
    UnknownLink(LinkId),
    /// Link connects a node to itself.
    #[error("link {link} connects node {node} to itself")]
    SelfLoopLink {
        /// Identifier of the self-loop link.
        link: LinkId,
        /// Repeated endpoint node identifier.
        node: NodeId,
    },
    /// Network has no fixed-head reservoir or tank boundary node.
    #[error("network must contain at least one fixed-head node (reservoir or tank)")]
    NoFixedHeadNode,
    /// Node has no path to any fixed-head boundary node.
    #[error("node {0} is disconnected from every fixed-head node")]
    DisconnectedNode(NodeId),
    /// Selected `numr` runtime does not support the requested float dtype.
    #[error("unsupported float dtype {0:?} for runtime")]
    UnsupportedDType(DType),
    /// Iterative hydraulic or sizing solver failed to converge within its iteration limit.
    #[error("solver did not converge in {iterations} iterations (max residual {max_residual:.3e})")]
    ConvergenceFailed {
        /// Number of iterations executed.
        iterations: usize,
        /// Final maximum residual magnitude.
        max_residual: f64,
    },
    /// Linearized nodal conductance matrix or hydraulic state became singular or non-finite.
    #[error("singular or non-finite hydraulic system: {0}")]
    SingularSystem(String),
}

pub(crate) fn check_finite(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() {
        return Err(FluidError::InvalidParameter(format!(
            "{field} must be finite, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_positive(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() || value <= 0.0 {
        return Err(FluidError::InvalidParameter(format!(
            "{field} must be finite and > 0, got {value}"
        )));
    }
    Ok(())
}

pub(crate) fn check_non_negative(value: f64, field: &str) -> Result<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(FluidError::InvalidParameter(format!(
            "{field} must be finite and >= 0, got {value}"
        )));
    }
    Ok(())
}
