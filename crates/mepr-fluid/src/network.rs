//! Pressurized pipe network graph model and topology validation.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;

use mepr_core::PipeRoughness;

use crate::error::{FluidError, Result, check_finite, check_non_negative, check_positive};

/// Unique node identifier in a [`PipeNetwork`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NodeId(pub u32);

impl NodeId {
    /// Creates a [`NodeId`] from a raw `u32` identifier.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Returns the raw `u32` identifier.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl From<u32> for NodeId {
    fn from(id: u32) -> Self {
        Self(id)
    }
}

impl fmt::Display for NodeId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Unique link identifier in a [`PipeNetwork`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LinkId(pub u32);

impl LinkId {
    /// Creates a [`LinkId`] from a raw `u32` identifier.
    #[must_use]
    pub const fn new(id: u32) -> Self {
        Self(id)
    }

    /// Returns the raw `u32` identifier.
    #[must_use]
    pub const fn raw(self) -> u32 {
        self.0
    }
}

impl From<u32> for LinkId {
    fn from(id: u32) -> Self {
        Self(id)
    }
}

impl fmt::Display for LinkId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Hydraulic boundary or demand node specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NodeKind {
    /// Demand or zero-demand junction with unknown hydraulic grade head.
    Junction {
        /// Node elevation above datum in meters.
        elevation_m: f64,
        /// Outflow demand in `m^3/s` (positive consumes flow; negative supplies flow).
        base_demand_m3_s: f64,
    },
    /// Infinite source or sink with fixed total hydraulic head.
    Reservoir {
        /// Fixed total hydraulic head above datum in meters.
        total_head_m: f64,
    },
    /// Storage tank modeled at fixed snapshot head `elevation_m + initial_level_m`.
    Tank {
        /// Tank bottom elevation above datum in meters.
        elevation_m: f64,
        /// Initial water surface level above tank bottom in meters (`min <= initial <= max`).
        initial_level_m: f64,
        /// Minimum operating water level above tank bottom in meters (`>= 0`).
        min_level_m: f64,
        /// Maximum operating water level above tank bottom in meters (`>= min_level_m`).
        max_level_m: f64,
        /// Cylindrical tank diameter in meters (`> 0`).
        diameter_m: f64,
    },
}

impl NodeKind {
    /// Validates node geometry and demand parameters.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Junction {
                elevation_m,
                base_demand_m3_s,
            } => {
                check_finite(elevation_m, "elevation_m")?;
                check_finite(base_demand_m3_s, "base_demand_m3_s")?;
            }
            Self::Reservoir { total_head_m } => {
                check_finite(total_head_m, "total_head_m")?;
            }
            Self::Tank {
                elevation_m,
                initial_level_m,
                min_level_m,
                max_level_m,
                diameter_m,
            } => {
                check_finite(elevation_m, "elevation_m")?;
                check_non_negative(min_level_m, "min_level_m")?;
                check_non_negative(max_level_m, "max_level_m")?;
                check_non_negative(initial_level_m, "initial_level_m")?;
                check_positive(diameter_m, "diameter_m")?;
                if max_level_m < min_level_m {
                    return Err(FluidError::InvalidParameter(format!(
                        "tank max_level_m ({max_level_m}) must be >= min_level_m ({min_level_m})"
                    )));
                }
                if initial_level_m < min_level_m || initial_level_m > max_level_m {
                    return Err(FluidError::OutOfRange(format!(
                        "tank initial_level_m ({initial_level_m}) must lie within [{min_level_m}, {max_level_m}]"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Returns `true` if this node is a fixed-head boundary (`Reservoir` or `Tank`).
    #[must_use]
    pub const fn is_fixed_head(&self) -> bool {
        matches!(self, Self::Reservoir { .. } | Self::Tank { .. })
    }

    /// Returns the fixed hydraulic head in meters for `Reservoir` or `Tank`, or `None` for
    /// `Junction`.
    #[must_use]
    pub const fn fixed_head_m(&self) -> Option<f64> {
        match *self {
            Self::Reservoir { total_head_m } => Some(total_head_m),
            Self::Tank {
                elevation_m,
                initial_level_m,
                ..
            } => Some(elevation_m + initial_level_m),
            Self::Junction { .. } => None,
        }
    }

    /// Returns node datum elevation in meters (free-surface elevation for `Reservoir`).
    #[must_use]
    pub const fn elevation_m(&self) -> f64 {
        match *self {
            Self::Junction { elevation_m, .. } | Self::Tank { elevation_m, .. } => elevation_m,
            Self::Reservoir { total_head_m } => total_head_m,
        }
    }

    /// Returns nodal outflow demand in `m^3/s` (`0.0` for fixed-head nodes).
    #[must_use]
    pub const fn demand_m3_s(&self) -> f64 {
        match *self {
            Self::Junction {
                base_demand_m3_s, ..
            } => base_demand_m3_s,
            Self::Reservoir { .. } | Self::Tank { .. } => 0.0,
        }
    }
}

/// Pipe wall friction model.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FrictionFormula {
    /// Empirical Hazen-Williams headloss formula parameterized by roughness coefficient `C`.
    HazenWilliams {
        /// Hazen-Williams `C` factor (`> 0`).
        c_factor: f64,
    },
    /// Darcy-Weisbach friction factor via Hagen-Poiseuille and Colebrook-White.
    DarcyWeisbach {
        /// Absolute pipe wall roughness height in meters (`>= 0`).
        roughness_m: f64,
    },
}

impl FrictionFormula {
    /// Creates a Hazen-Williams specification from a [`PipeRoughness`] preset.
    #[must_use]
    pub const fn from_hazen_williams(roughness: PipeRoughness) -> Self {
        Self::HazenWilliams {
            c_factor: roughness.c_factor(),
        }
    }

    /// Creates a Darcy-Weisbach specification from a [`PipeRoughness`] preset.
    #[must_use]
    pub const fn from_darcy_weisbach(roughness: PipeRoughness) -> Self {
        Self::DarcyWeisbach {
            roughness_m: roughness.epsilon_m(),
        }
    }

    /// Validates friction parameters against pipe diameter.
    pub fn validate(&self, diameter_m: f64) -> Result<()> {
        check_positive(diameter_m, "diameter_m")?;
        match *self {
            Self::HazenWilliams { c_factor } => check_positive(c_factor, "c_factor"),
            Self::DarcyWeisbach { roughness_m } => {
                check_non_negative(roughness_m, "roughness_m")?;
                if roughness_m >= diameter_m {
                    return Err(FluidError::OutOfRange(format!(
                        "roughness_m ({roughness_m}) must be < diameter_m ({diameter_m})"
                    )));
                }
                Ok(())
            }
        }
    }
}

/// Centrifugal pump head-flow curve fitted to `H = a - b * Q^c` in SI units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PumpCurve {
    /// Three operating points `(flow_m3_s, head_m)` with `0 <= Q1 < Q2 < Q3` and `H1 > H2 > H3 >= 0`.
    ThreePoint {
        /// Low-flow point `(flow_m3_s, head_m)`.
        p1: (f64, f64),
        /// Design-flow point `(flow_m3_s, head_m)`.
        p2: (f64, f64),
        /// High-flow point `(flow_m3_s, head_m)`.
        p3: (f64, f64),
    },
    /// Power-law pump curve `H = shutoff_head_m - coeff * Q^exponent` (`exponent = 2.0` is quadratic).
    PowerLaw {
        /// Shutoff head `a` at zero flow in meters (`> 0`).
        shutoff_head_m: f64,
        /// Head drop coefficient `b` in `m / (m^3/s)^c` (`> 0`).
        coeff: f64,
        /// Flow exponent `c` (`> 0`, typically `2.0`).
        exponent: f64,
    },
}

impl PumpCurve {
    /// Constructs a validated three-point pump curve from `(flow_m3_s, head_m)` pairs.
    pub fn three_point(p1: (f64, f64), p2: (f64, f64), p3: (f64, f64)) -> Result<Self> {
        let curve = Self::ThreePoint { p1, p2, p3 };
        curve.validate()?;
        Ok(curve)
    }

    /// Constructs a validated quadratic pump curve `H = shutoff_head_m - coeff * Q^2`.
    pub fn quadratic(shutoff_head_m: f64, coeff: f64) -> Result<Self> {
        Self::power_law(shutoff_head_m, coeff, 2.0)
    }

    /// Constructs a validated power-law pump curve `H = shutoff_head_m - coeff * Q^exponent`.
    pub fn power_law(shutoff_head_m: f64, coeff: f64, exponent: f64) -> Result<Self> {
        let curve = Self::PowerLaw {
            shutoff_head_m,
            coeff,
            exponent,
        };
        curve.validate()?;
        Ok(curve)
    }

    /// Validates the pump curve and ensures power-law coefficients `(a, b, c)` exist.
    pub fn validate(&self) -> Result<()> {
        self.fit_coefficients().map(|_| ())
    }

    /// Returns fitted power-law parameters `(a, b, c)` for `H(Q) = a - b * Q^c`.
    pub fn fit_coefficients(&self) -> Result<(f64, f64, f64)> {
        match *self {
            Self::PowerLaw {
                shutoff_head_m,
                coeff,
                exponent,
            } => {
                check_positive(shutoff_head_m, "shutoff_head_m")?;
                check_positive(coeff, "coeff")?;
                check_positive(exponent, "exponent")?;
                Ok((shutoff_head_m, coeff, exponent))
            }
            Self::ThreePoint {
                p1: (q1, h1),
                p2: (q2, h2),
                p3: (q3, h3),
            } => fit_three_point_pump(q1, h1, q2, h2, q3, h3),
        }
    }

    /// Evaluates positive pump head gain in meters at forward flow `flow_m3_s >= 0`.
    pub fn head_gain_m(&self, flow_m3_s: f64) -> Result<f64> {
        check_non_negative(flow_m3_s, "flow_m3_s")?;
        let (a, b, c) = self.fit_coefficients()?;
        Ok(a - b * flow_m3_s.powf(c))
    }
}

fn fit_three_point_pump(
    q1: f64,
    h1: f64,
    q2: f64,
    h2: f64,
    q3: f64,
    h3: f64,
) -> Result<(f64, f64, f64)> {
    check_non_negative(q1, "p1.flow_m3_s")?;
    check_positive(q2, "p2.flow_m3_s")?;
    check_positive(q3, "p3.flow_m3_s")?;
    check_positive(h1, "p1.head_m")?;
    check_non_negative(h2, "p2.head_m")?;
    check_non_negative(h3, "p3.head_m")?;

    if !(q1 < q2 && q2 < q3) {
        return Err(FluidError::InvalidParameter(format!(
            "pump curve flows must strictly increase: got ({q1}, {q2}, {q3})"
        )));
    }
    if !(h1 > h2 && h2 > h3) {
        return Err(FluidError::InvalidParameter(format!(
            "pump curve heads must strictly decrease: got ({h1}, {h2}, {h3})"
        )));
    }

    let dh12 = h1 - h2;
    let dh13 = h1 - h3;
    let ratio = dh13 / dh12;

    if q1 == 0.0 {
        let c = ratio.ln() / (q3 / q2).ln();
        let b = dh12 / q2.powf(c);
        if !c.is_finite() || c <= 0.0 || !b.is_finite() || b <= 0.0 {
            return Err(FluidError::InvalidParameter(
                "pump curve yielded non-finite or non-positive coefficients".to_string(),
            ));
        }
        return Ok((h1, b, c));
    }

    let l21 = (q2 / q1).ln();
    let l31 = (q3 / q1).ln();
    let min_ratio = l31 / l21;
    if ratio <= min_ratio {
        return Err(FluidError::InvalidParameter(
            "three-point pump curve cannot fit H = a - b * Q^c with c > 0".to_string(),
        ));
    }

    let eval_g = |c: f64| -> f64 { (c * l31).exp_m1() / (c * l21).exp_m1() };
    let mut lo = 1.0e-6;
    while eval_g(lo) >= ratio {
        lo *= 0.5;
        if lo < 1.0e-12 {
            return Err(FluidError::InvalidParameter(
                "failed to bracket lower pump curve exponent".to_string(),
            ));
        }
    }

    let mut hi = 1.0;
    while eval_g(hi) < ratio {
        hi *= 2.0;
        if hi > 256.0 {
            return Err(FluidError::InvalidParameter(
                "three-point pump curve exponent exceeds 256".to_string(),
            ));
        }
    }

    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if eval_g(mid) < ratio {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let c = 0.5 * (lo + hi);
    let b = dh12 / (q1.powf(c) * (c * l21).exp_m1());
    let a = h1 + b * q1.powf(c);

    if !a.is_finite() || a <= 0.0 || !b.is_finite() || b <= 0.0 || !c.is_finite() || c <= 0.0 {
        return Err(FluidError::InvalidParameter(
            "three-point pump fit produced invalid coefficients".to_string(),
        ));
    }
    Ok((a, b, c))
}

/// Hydraulic link element connecting two distinct nodes (`from -> to`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LinkKind {
    /// Circular pressurized pipe with major friction and local minor loss.
    Pipe {
        /// Pipe length in meters (`> 0`).
        length_m: f64,
        /// Internal pipe diameter in meters (`> 0`).
        diameter_m: f64,
        /// Sum of minor loss coefficients `K` (`>= 0`).
        minor_loss_k: f64,
        /// Wall friction formulation.
        formula: FrictionFormula,
    },
    /// Booster pump adding head from `from` (suction) to `to` (discharge).
    Pump {
        /// Pump head-flow characteristic curve.
        curve: PumpCurve,
    },
    /// Throttling or isolation valve parameterized by diameter, body loss, and opening fraction.
    Valve {
        /// Nominal valve diameter in meters (`> 0`).
        diameter_m: f64,
        /// Fully-open minor loss coefficient `K` (`>= 0`).
        minor_loss_k: f64,
        /// Dimensionless opening fraction in `0.0..=1.0` (`0.0` closed, `1.0` fully open).
        setting: f64,
    },
}

impl LinkKind {
    /// Validates link dimensions, friction parameters, pump curve, or valve setting.
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Pipe {
                length_m,
                diameter_m,
                minor_loss_k,
                formula,
            } => {
                check_positive(length_m, "length_m")?;
                check_positive(diameter_m, "diameter_m")?;
                check_non_negative(minor_loss_k, "minor_loss_k")?;
                formula.validate(diameter_m)?;
            }
            Self::Pump { curve } => {
                curve.validate()?;
            }
            Self::Valve {
                diameter_m,
                minor_loss_k,
                setting,
            } => {
                check_positive(diameter_m, "diameter_m")?;
                check_non_negative(minor_loss_k, "minor_loss_k")?;
                check_finite(setting, "setting")?;
                if !(0.0..=1.0).contains(&setting) {
                    return Err(FluidError::OutOfRange(format!(
                        "valve setting must be within [0.0, 1.0], got {setting}"
                    )));
                }
            }
        }
        Ok(())
    }
}

/// Node record stored inside a [`PipeNetwork`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Node {
    /// Unique node identifier.
    pub id: NodeId,
    /// Hydraulic node type and parameters.
    pub kind: NodeKind,
}

/// Directed link record stored inside a [`PipeNetwork`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Link {
    /// Unique link identifier.
    pub id: LinkId,
    /// Upstream (start) node identifier.
    pub from: NodeId,
    /// Downstream (end) node identifier.
    pub to: NodeId,
    /// Hydraulic link type and parameters.
    pub kind: LinkKind,
}

/// Validated pressurized pipe network graph.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PipeNetwork {
    nodes: Vec<Node>,
    links: Vec<Link>,
    node_index: HashMap<NodeId, usize>,
    link_index: HashMap<LinkId, usize>,
}

impl PipeNetwork {
    /// Creates an empty [`PipeNetwork`].
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Constructs and validates a [`PipeNetwork`] from node and link slices.
    pub fn from_parts(nodes: Vec<Node>, links: Vec<Link>) -> Result<Self> {
        let mut net = Self::new();
        for node in nodes {
            net.add_node(node.id, node.kind)?;
        }
        for link in links {
            net.add_link(link.id, link.from, link.to, link.kind)?;
        }
        net.validate()?;
        Ok(net)
    }

    /// Adds a validated node to the network, rejecting duplicate identifiers.
    pub fn add_node(&mut self, id: NodeId, kind: NodeKind) -> Result<&mut Self> {
        kind.validate()?;
        if self.node_index.contains_key(&id) {
            return Err(FluidError::DuplicateNode(id));
        }
        let idx = self.nodes.len();
        self.nodes.push(Node { id, kind });
        self.node_index.insert(id, idx);
        Ok(self)
    }

    /// Adds a demand junction node.
    pub fn add_junction(
        &mut self,
        id: NodeId,
        elevation_m: f64,
        base_demand_m3_s: f64,
    ) -> Result<&mut Self> {
        self.add_node(
            id,
            NodeKind::Junction {
                elevation_m,
                base_demand_m3_s,
            },
        )
    }

    /// Adds a fixed-head reservoir node.
    pub fn add_reservoir(&mut self, id: NodeId, total_head_m: f64) -> Result<&mut Self> {
        self.add_node(id, NodeKind::Reservoir { total_head_m })
    }

    /// Adds a cylindrical storage tank node.
    pub fn add_tank(
        &mut self,
        id: NodeId,
        elevation_m: f64,
        initial_level_m: f64,
        min_level_m: f64,
        max_level_m: f64,
        diameter_m: f64,
    ) -> Result<&mut Self> {
        self.add_node(
            id,
            NodeKind::Tank {
                elevation_m,
                initial_level_m,
                min_level_m,
                max_level_m,
                diameter_m,
            },
        )
    }

    /// Adds a validated link connecting `from` to `to`, rejecting duplicates, self-loops, and
    /// unknown endpoints.
    pub fn add_link(
        &mut self,
        id: LinkId,
        from: NodeId,
        to: NodeId,
        kind: LinkKind,
    ) -> Result<&mut Self> {
        kind.validate()?;
        if self.link_index.contains_key(&id) {
            return Err(FluidError::DuplicateLink(id));
        }
        if from == to {
            return Err(FluidError::SelfLoopLink {
                link: id,
                node: from,
            });
        }
        if !self.node_index.contains_key(&from) {
            return Err(FluidError::UnknownNode(from));
        }
        if !self.node_index.contains_key(&to) {
            return Err(FluidError::UnknownNode(to));
        }
        let idx = self.links.len();
        self.links.push(Link { id, from, to, kind });
        self.link_index.insert(id, idx);
        Ok(self)
    }

    /// Adds a circular pipe link.
    #[allow(clippy::too_many_arguments)]
    pub fn add_pipe(
        &mut self,
        id: LinkId,
        from: NodeId,
        to: NodeId,
        length_m: f64,
        diameter_m: f64,
        minor_loss_k: f64,
        formula: FrictionFormula,
    ) -> Result<&mut Self> {
        self.add_link(
            id,
            from,
            to,
            LinkKind::Pipe {
                length_m,
                diameter_m,
                minor_loss_k,
                formula,
            },
        )
    }

    /// Adds a booster pump link oriented from suction node `from` to discharge node `to`.
    pub fn add_pump(
        &mut self,
        id: LinkId,
        from: NodeId,
        to: NodeId,
        curve: PumpCurve,
    ) -> Result<&mut Self> {
        self.add_link(id, from, to, LinkKind::Pump { curve })
    }

    /// Adds a valve link between `from` and `to`.
    pub fn add_valve(
        &mut self,
        id: LinkId,
        from: NodeId,
        to: NodeId,
        diameter_m: f64,
        minor_loss_k: f64,
        setting: f64,
    ) -> Result<&mut Self> {
        self.add_link(
            id,
            from,
            to,
            LinkKind::Valve {
                diameter_m,
                minor_loss_k,
                setting,
            },
        )
    }

    /// Validates all node/link invariants, at least one fixed-head node, and full connectivity to
    /// fixed-head boundary nodes.
    pub fn validate(&self) -> Result<()> {
        let mut seen_nodes = HashSet::with_capacity(self.nodes.len());
        let mut fixed_heads = Vec::new();
        for (idx, node) in self.nodes.iter().enumerate() {
            node.kind.validate()?;
            if !seen_nodes.insert(node.id) {
                return Err(FluidError::DuplicateNode(node.id));
            }
            if node.kind.is_fixed_head() {
                fixed_heads.push(idx);
            }
        }
        if fixed_heads.is_empty() {
            return Err(FluidError::NoFixedHeadNode);
        }

        let mut seen_links = HashSet::with_capacity(self.links.len());
        let mut adj = vec![Vec::new(); self.nodes.len()];
        for link in &self.links {
            link.kind.validate()?;
            if !seen_links.insert(link.id) {
                return Err(FluidError::DuplicateLink(link.id));
            }
            if link.from == link.to {
                return Err(FluidError::SelfLoopLink {
                    link: link.id,
                    node: link.from,
                });
            }
            let u = *self
                .node_index
                .get(&link.from)
                .ok_or(FluidError::UnknownNode(link.from))?;
            let v = *self
                .node_index
                .get(&link.to)
                .ok_or(FluidError::UnknownNode(link.to))?;
            adj[u].push(v);
            adj[v].push(u);
        }

        let mut visited = vec![false; self.nodes.len()];
        let mut queue = VecDeque::new();
        for &src in &fixed_heads {
            visited[src] = true;
            queue.push_back(src);
        }
        while let Some(u) = queue.pop_front() {
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        for (idx, &ok) in visited.iter().enumerate() {
            if !ok {
                return Err(FluidError::DisconnectedNode(self.nodes[idx].id));
            }
        }

        Ok(())
    }

    /// Returns all nodes in insertion order.
    #[must_use]
    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// Returns all links in insertion order.
    #[must_use]
    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// Looks up a node by [`NodeId`].
    #[must_use]
    pub fn node(&self, id: NodeId) -> Option<&Node> {
        self.node_index.get(&id).map(|&idx| &self.nodes[idx])
    }

    /// Looks up a link by [`LinkId`].
    #[must_use]
    pub fn link(&self, id: LinkId) -> Option<&Link> {
        self.link_index.get(&id).map(|&idx| &self.links[idx])
    }
}

#[cfg(test)]
mod tests {
    use super::{FrictionFormula, LinkId, NodeId, PipeNetwork, PumpCurve};
    use crate::error::{FluidError, Result};

    #[test]
    fn network_validation_rejects_topology_and_dimension_errors() -> Result<()> {
        let mut no_fixed = PipeNetwork::new();
        no_fixed.add_junction(NodeId(1), 0.0, 0.01)?;
        assert!(matches!(
            no_fixed.validate(),
            Err(FluidError::NoFixedHeadNode)
        ));

        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 30.0)?;
        net.add_junction(NodeId(2), 10.0, 0.02)?;
        net.add_junction(NodeId(3), 5.0, 0.01)?;

        assert!(matches!(
            net.add_reservoir(NodeId(1), 25.0),
            Err(FluidError::DuplicateNode(NodeId(1)))
        ));
        assert!(matches!(
            net.add_pipe(
                LinkId(1),
                NodeId(1),
                NodeId(1),
                100.0,
                0.1,
                0.0,
                FrictionFormula::HazenWilliams { c_factor: 130.0 },
            ),
            Err(FluidError::SelfLoopLink {
                link: LinkId(1),
                node: NodeId(1),
            })
        ));
        assert!(matches!(
            net.add_pipe(
                LinkId(1),
                NodeId(1),
                NodeId(99),
                100.0,
                0.1,
                0.0,
                FrictionFormula::HazenWilliams { c_factor: 130.0 },
            ),
            Err(FluidError::UnknownNode(NodeId(99)))
        ));
        assert!(matches!(
            net.add_pipe(
                LinkId(1),
                NodeId(1),
                NodeId(2),
                0.0,
                0.1,
                0.0,
                FrictionFormula::HazenWilliams { c_factor: 130.0 },
            ),
            Err(FluidError::InvalidParameter(_))
        ));

        net.add_pipe(
            LinkId(1),
            NodeId(1),
            NodeId(2),
            100.0,
            0.15,
            0.0,
            FrictionFormula::DarcyWeisbach {
                roughness_m: 1.5e-4,
            },
        )?;
        assert!(matches!(
            net.add_pipe(
                LinkId(1),
                NodeId(2),
                NodeId(3),
                50.0,
                0.15,
                0.0,
                FrictionFormula::HazenWilliams { c_factor: 130.0 },
            ),
            Err(FluidError::DuplicateLink(LinkId(1)))
        ));

        // Node 3 is still disconnected from reservoir 1.
        assert!(matches!(
            net.validate(),
            Err(FluidError::DisconnectedNode(NodeId(3)))
        ));

        net.add_pipe(
            LinkId(2),
            NodeId(2),
            NodeId(3),
            50.0,
            0.15,
            0.0,
            FrictionFormula::HazenWilliams { c_factor: 130.0 },
        )?;
        net.validate()?;
        Ok(())
    }

    #[test]
    fn pump_curve_three_point_and_quadratic_fit_exact() -> Result<()> {
        let q0 = 0.0;
        let h0 = 40.0;
        let q1 = 0.02;
        let h1 = 36.0;
        let q2 = 0.04;
        let h2 = 24.0;
        let curve = PumpCurve::three_point((q0, h0), (q1, h1), (q2, h2))?;
        let (a, b, c) = curve.fit_coefficients()?;
        assert!((a - 40.0).abs() < 1.0e-12);
        assert!((c - 2.0).abs() < 1.0e-12);
        assert!((b - 10_000.0).abs() < 1.0e-8);
        assert!((curve.head_gain_m(0.02)? - 36.0).abs() < 1.0e-12);
        assert!((curve.head_gain_m(0.04)? - 24.0).abs() < 1.0e-12);

        // Positive minimum flow three-point curve (Q1 > 0)
        let nonzero = PumpCurve::three_point((0.01, 39.0), (0.02, 36.0), (0.04, 24.0))?;
        let (an, bn, cn) = nonzero.fit_coefficients()?;
        assert!((an - 40.0).abs() < 1.0e-9);
        assert!((bn - 10_000.0).abs() < 1.0e-5);
        assert!((cn - 2.0).abs() < 1.0e-9);

        assert!(matches!(
            PumpCurve::three_point((0.02, 30.0), (0.01, 35.0), (0.04, 20.0)),
            Err(FluidError::InvalidParameter(_))
        ));
        assert!(matches!(
            PumpCurve::quadratic(-5.0, 100.0),
            Err(FluidError::InvalidParameter(_))
        ));
        Ok(())
    }
}
