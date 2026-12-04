//! Todini-Pilati Global Gradient Algorithm (GGA) pressurized pipe network solver on `numr`.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::PI;

use mepr_core::FluidSpec;
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{BinaryOps, MatmulOps, ScalarOps, TensorOps};
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::{FluidError, Result, check_positive};
use crate::hydraulics::{DEFAULT_FLOW_REGULARIZATION_M3_S, GRAVITY_M_S2, link_headloss_and_deriv};
use crate::network::{LinkId, LinkKind, NodeId, PipeNetwork};

/// Thermophysical fluid specification alias used by pipe and duct solvers.
pub type FluidProperties = FluidSpec;

const INITIAL_PIPE_VELOCITY_M_S: f64 = 0.3048;

/// Configuration for the Global Gradient Algorithm pressurized pipe solver.
#[derive(Debug, Clone, PartialEq)]
pub struct GgaConfig {
    /// Maximum GGA Newton iterations (`>= 1`).
    pub max_iterations: usize,
    /// Convergence tolerance on nodal head step and link energy residual in meters (`> 0`).
    pub head_tolerance_m: f64,
    /// Convergence tolerance on link flow step and nodal mass-balance residual in `m^3/s` (`> 0`).
    pub flow_tolerance_m3_s: f64,
    /// Floating-point tensor dtype (`DType::F64` or `DType::F32`).
    pub dtype: DType,
    /// Fluid properties (density and dynamic viscosity).
    pub fluid: FluidProperties,
}

impl Default for GgaConfig {
    fn default() -> Self {
        Self {
            max_iterations: 100,
            head_tolerance_m: 1.0e-7,
            flow_tolerance_m3_s: 1.0e-9,
            dtype: DType::F64,
            fluid: FluidProperties::water_20c(),
        }
    }
}

impl GgaConfig {
    /// Returns recommended solver tolerances for `dtype` (`DType::F64` or `DType::F32`).
    pub fn for_dtype(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F64 => Ok(Self::default()),
            DType::F32 => Ok(Self {
                max_iterations: 100,
                head_tolerance_m: 1.0e-4,
                flow_tolerance_m3_s: 1.0e-6,
                dtype,
                fluid: FluidProperties::water_20c(),
            }),
            other => Err(FluidError::UnsupportedDType(other)),
        }
    }

    /// Validates iteration limit, positive tolerances, and fluid properties.
    pub fn validate(&self) -> Result<()> {
        if self.max_iterations == 0 {
            return Err(FluidError::InvalidParameter(
                "max_iterations must be >= 1".to_string(),
            ));
        }
        check_positive(self.head_tolerance_m, "head_tolerance_m")?;
        check_positive(self.flow_tolerance_m3_s, "flow_tolerance_m3_s")?;
        self.fluid.validate()?;
        Ok(())
    }
}

/// Converged steady-state hydraulic solution for a [`PipeNetwork`].
#[derive(Debug, Clone, PartialEq)]
pub struct NetworkSolution {
    /// Total hydraulic grade head at each node in meters (`m`).
    pub node_heads_m: BTreeMap<NodeId, f64>,
    /// Gauge pressure at each node in pascals (`Pa`, `rho * g * (H - z)`).
    pub node_pressures_pa: BTreeMap<NodeId, f64>,
    /// Signed volumetric flow rate in each link (`from -> to`) in `m^3/s`.
    pub link_flows_m3_s: BTreeMap<LinkId, f64>,
    /// Signed mean fluid velocity in each link in `m/s` (`0.0` for pumps).
    pub link_velocities_m_s: BTreeMap<LinkId, f64>,
    /// Headloss `H_from - H_to` across each link in meters (negative for pumping head gain).
    pub link_headlosses_m: BTreeMap<LinkId, f64>,
    /// Dimensionless Reynolds number in each link (`0.0` for pumps).
    pub link_reynolds: BTreeMap<LinkId, f64>,
    /// Number of GGA iterations executed.
    pub iterations: usize,
    /// Maximum final mass-balance or energy-balance residual across nodes and links.
    pub max_residual: f64,
}

impl NetworkSolution {
    /// Returns total hydraulic head in meters for `id`.
    pub fn node_head_m(&self, id: NodeId) -> Result<f64> {
        self.node_heads_m
            .get(&id)
            .copied()
            .ok_or(FluidError::UnknownNode(id))
    }

    /// Returns gauge pressure in pascals (`Pa`) for `id`.
    pub fn node_pressure_pa(&self, id: NodeId) -> Result<f64> {
        self.node_pressures_pa
            .get(&id)
            .copied()
            .ok_or(FluidError::UnknownNode(id))
    }

    /// Returns volumetric flow rate (`m^3/s`) for `id` (`from -> to`).
    pub fn link_flow_m3_s(&self, id: LinkId) -> Result<f64> {
        self.link_flows_m3_s
            .get(&id)
            .copied()
            .ok_or(FluidError::UnknownLink(id))
    }

    /// Returns mean flow velocity (`m/s`) for `id` (`0.0` for pumps).
    pub fn link_velocity_m_s(&self, id: LinkId) -> Result<f64> {
        self.link_velocities_m_s
            .get(&id)
            .copied()
            .ok_or(FluidError::UnknownLink(id))
    }

    /// Returns headloss (`H_from - H_to`, meters) for `id`.
    pub fn link_headloss_m(&self, id: LinkId) -> Result<f64> {
        self.link_headlosses_m
            .get(&id)
            .copied()
            .ok_or(FluidError::UnknownLink(id))
    }

    /// Returns dimensionless Reynolds number for `id` (`0.0` for pumps).
    pub fn link_reynolds(&self, id: LinkId) -> Result<f64> {
        self.link_reynolds
            .get(&id)
            .copied()
            .ok_or(FluidError::UnknownLink(id))
    }
}

/// Solves a pressurized pipe network on the default CPU [`CpuRuntime`].
pub fn solve_pipe_network_cpu(
    network: &PipeNetwork,
    config: &GgaConfig,
) -> Result<NetworkSolution> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    solve_pipe_network::<CpuRuntime>(&client, network, config)
}

/// Solves a pressurized pipe network using the Todini-Pilati (1988) Global Gradient Algorithm on
/// `numr::Runtime`.
///
/// Supports `DType::F64` and `DType::F32` on runtimes that compute the selected float dtype.
pub fn solve_pipe_network<R: Runtime<DType = DType>>(
    client: &R::Client,
    network: &PipeNetwork,
    config: &GgaConfig,
) -> Result<NetworkSolution>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    if !matches!(config.dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(config.dtype) {
        return Err(FluidError::UnsupportedDType(config.dtype));
    }
    config.validate()?;
    network.validate()?;

    let nodes = network.nodes();
    let links = network.links();

    let mut junction_ids = Vec::new();
    let mut junction_map = HashMap::new();
    let mut q_demand_host = Vec::new();
    let mut fixed_heads = HashMap::new();
    let mut fixed_sum = 0.0;
    let mut fixed_count = 0usize;

    for node in nodes {
        if let Some(head) = node.kind.fixed_head_m() {
            fixed_heads.insert(node.id, head);
            fixed_sum += head;
            fixed_count += 1;
        } else {
            let j_idx = junction_ids.len();
            junction_ids.push(node.id);
            junction_map.insert(node.id, j_idx);
            q_demand_host.push(node.kind.demand_m3_s());
        }
    }

    if links.is_empty() {
        return build_solution(
            network,
            &config.fluid,
            &fixed_heads,
            &junction_ids,
            &[],
            &[],
            0,
            0.0,
        );
    }

    if junction_ids.is_empty() {
        let (q_host, iters, max_res) = solve_fixed_head_links(network, config, &fixed_heads)?;
        return build_solution(
            network,
            &config.fluid,
            &fixed_heads,
            &junction_ids,
            &[],
            &q_host,
            iters,
            max_res,
        );
    }

    let np = links.len();
    let nj = junction_ids.len();
    let device = client.device();
    let dtype = config.dtype;

    let mut a12_host = vec![0.0; np * nj];
    let mut a10_h0_host = vec![0.0; np];

    for (l_idx, link) in links.iter().enumerate() {
        if let Some(&j_from) = junction_map.get(&link.from) {
            a12_host[l_idx * nj + j_from] = -1.0;
        } else if let Some(&h_from) = fixed_heads.get(&link.from) {
            a10_h0_host[l_idx] -= h_from;
        }

        if let Some(&j_to) = junction_map.get(&link.to) {
            a12_host[l_idx * nj + j_to] = 1.0;
        } else if let Some(&h_to) = fixed_heads.get(&link.to) {
            a10_h0_host[l_idx] += h_to;
        }
    }

    let a12 = tensor_from_f64::<R>(&a12_host, &[np, nj], dtype, device)?;
    let a21 = a12.t()?.contiguous()?;
    let a10_h0 = tensor_from_f64::<R>(&a10_h0_host, &[np, 1], dtype, device)?;
    let q_demand = tensor_from_f64::<R>(&q_demand_host, &[nj, 1], dtype, device)?;

    let mut q_host = initial_link_flows(links)?;
    let avg_fixed_head = fixed_sum / (fixed_count as f64);
    let mut h_host = vec![avg_fixed_head; nj];
    let mut q_tensor = tensor_from_f64::<R>(&q_host, &[np, 1], dtype, device)?;

    let mut last_residual = f64::INFINITY;
    for iter in 0..config.max_iterations {
        let mut h_l_host = Vec::with_capacity(np);
        let mut d_inv_host = Vec::with_capacity(np);
        for (l_idx, link) in links.iter().enumerate() {
            let (h_l, dh_dq) = link_headloss_and_deriv(
                &link.kind,
                q_host[l_idx],
                &config.fluid,
                DEFAULT_FLOW_REGULARIZATION_M3_S,
            )?;
            if !h_l.is_finite() || !dh_dq.is_finite() || dh_dq <= 0.0 {
                return Err(FluidError::SingularSystem(format!(
                    "non-finite or non-positive derivative on link {}: h_l={h_l}, dh_dq={dh_dq}",
                    link.id
                )));
            }
            h_l_host.push(h_l);
            d_inv_host.push(1.0 / dh_dq);
        }

        let h_l = tensor_from_f64::<R>(&h_l_host, &[np, 1], dtype, device)?;
        let d_inv = tensor_from_f64::<R>(&d_inv_host, &[np, 1], dtype, device)?;

        // Reduced nodal conductance matrix: G = A_21 * N^{-1} * A_12
        let n_inv_a12 = client.mul(&d_inv, &a12)?;
        let conductance = client.matmul(&a21, &n_inv_a12)?;

        let link_head_rhs = client.add(&h_l, &a10_h0)?;
        let q_corr = client.sub(&q_tensor, &client.mul(&d_inv, &link_head_rhs)?)?;
        let rhs = client.sub(&client.matmul(&a21, &q_corr)?, &q_demand)?;

        let h_next =
            LinearAlgebraAlgorithms::solve(client, &conductance.contiguous()?, &rhs.contiguous()?)?;

        let a12_h = client.matmul(&a12, &h_next)?;
        let energy_term = client.add(&link_head_rhs, &a12_h)?;
        let q_next = client.sub(&q_tensor, &client.mul(&d_inv, &energy_term)?)?;
        let mass_res = client.sub(&client.matmul(&a21, &q_next)?, &q_demand)?;

        let h_next_host = tensor_to_f64_vec(&h_next)?;
        let mut q_next_host = tensor_to_f64_vec(&q_next)?;
        let mass_res_host = tensor_to_f64_vec(&mass_res)?;

        ensure_all_finite(&h_next_host, "nodal heads")?;
        ensure_all_finite(&q_next_host, "link flows")?;
        ensure_all_finite(&mass_res_host, "mass-balance residual")?;

        // Prevent unphysical sign flips across Q = 0 on active pumps when lift < shutoff head.
        let mut clamped_pump = false;
        for (l_idx, link) in links.iter().enumerate() {
            if let LinkKind::Pump { curve } = link.kind
                && q_host[l_idx] > 0.0
                && q_next_host[l_idx] <= 0.0
            {
                let (a, _, _) = curve.fit_coefficients()?;
                let h_from = node_head_lookup(&fixed_heads, &junction_map, &h_next_host, link.from);
                let h_to = node_head_lookup(&fixed_heads, &junction_map, &h_next_host, link.to);
                if (h_to - h_from) < a {
                    q_next_host[l_idx] =
                        (0.25 * q_host[l_idx]).max(DEFAULT_FLOW_REGULARIZATION_M3_S);
                    clamped_pump = true;
                }
            }
        }

        let max_dh = max_abs_diff(&h_next_host, &h_host);
        let max_dq = max_abs_diff(&q_next_host, &q_host);
        let max_mass_res = max_abs(&mass_res_host);

        let mut max_energy_res = 0.0_f64;
        for (l_idx, link) in links.iter().enumerate() {
            let (h_l_next, _) = link_headloss_and_deriv(
                &link.kind,
                q_next_host[l_idx],
                &config.fluid,
                DEFAULT_FLOW_REGULARIZATION_M3_S,
            )?;
            let h_from = node_head_lookup(&fixed_heads, &junction_map, &h_next_host, link.from);
            let h_to = node_head_lookup(&fixed_heads, &junction_map, &h_next_host, link.to);
            let err = (h_l_next + h_to - h_from).abs();
            if err > max_energy_res {
                max_energy_res = err;
            }
        }

        last_residual = max_mass_res.max(max_energy_res);
        h_host = h_next_host;
        q_host = q_next_host;
        q_tensor = if clamped_pump {
            tensor_from_f64::<R>(&q_host, &[np, 1], dtype, device)?
        } else {
            q_next
        };

        if iter >= 1
            && max_dh <= config.head_tolerance_m
            && max_dq <= config.flow_tolerance_m3_s
            && max_mass_res <= config.flow_tolerance_m3_s
            && max_energy_res <= config.head_tolerance_m
        {
            return build_solution(
                network,
                &config.fluid,
                &fixed_heads,
                &junction_ids,
                &h_host,
                &q_host,
                iter + 1,
                last_residual,
            );
        }
    }

    Err(FluidError::ConvergenceFailed {
        iterations: config.max_iterations,
        max_residual: last_residual,
    })
}

fn solve_fixed_head_links(
    network: &PipeNetwork,
    config: &GgaConfig,
    fixed_heads: &HashMap<NodeId, f64>,
) -> Result<(Vec<f64>, usize, f64)> {
    let links = network.links();
    let mut flows = initial_link_flows(links)?;
    let mut total_iters = 0usize;
    let mut worst_res = 0.0_f64;

    for (idx, link) in links.iter().enumerate() {
        let h_from = fixed_heads
            .get(&link.from)
            .copied()
            .ok_or(FluidError::UnknownNode(link.from))?;
        let h_to = fixed_heads
            .get(&link.to)
            .copied()
            .ok_or(FluidError::UnknownNode(link.to))?;
        let target_dh = h_from - h_to;

        let mut q = flows[idx];
        let mut converged = false;
        let mut res = f64::INFINITY;

        for iter in 0..config.max_iterations {
            total_iters = total_iters.max(iter + 1);
            let (h_l, dh_dq) = link_headloss_and_deriv(
                &link.kind,
                q,
                &config.fluid,
                DEFAULT_FLOW_REGULARIZATION_M3_S,
            )?;
            let err = h_l - target_dh;
            res = err.abs();
            let dq = err / dh_dq;
            q -= dq;
            if res <= config.head_tolerance_m && dq.abs() <= config.flow_tolerance_m3_s {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err(FluidError::ConvergenceFailed {
                iterations: config.max_iterations,
                max_residual: res,
            });
        }
        flows[idx] = q;
        worst_res = worst_res.max(res);
    }

    Ok((flows, total_iters, worst_res))
}

#[allow(clippy::too_many_arguments)]
fn build_solution(
    network: &PipeNetwork,
    fluid: &FluidProperties,
    fixed_heads: &HashMap<NodeId, f64>,
    junction_ids: &[NodeId],
    h_junctions: &[f64],
    q_links: &[f64],
    iterations: usize,
    max_residual: f64,
) -> Result<NetworkSolution> {
    let mut node_heads_m = BTreeMap::new();
    let mut node_pressures_pa = BTreeMap::new();

    let mut j_heads = HashMap::with_capacity(junction_ids.len());
    for (&id, &head) in junction_ids.iter().zip(h_junctions.iter()) {
        j_heads.insert(id, head);
    }

    let gamma = fluid.density_kg_m3 * GRAVITY_M_S2;
    for node in network.nodes() {
        let head = fixed_heads
            .get(&node.id)
            .copied()
            .or_else(|| j_heads.get(&node.id).copied())
            .ok_or(FluidError::UnknownNode(node.id))?;
        let pressure = gamma * (head - node.kind.elevation_m());
        node_heads_m.insert(node.id, head);
        node_pressures_pa.insert(node.id, pressure);
    }

    let mut link_flows_m3_s = BTreeMap::new();
    let mut link_velocities_m_s = BTreeMap::new();
    let mut link_headlosses_m = BTreeMap::new();
    let mut link_reynolds = BTreeMap::new();

    for (link, &flow) in network.links().iter().zip(q_links.iter()) {
        let (h_l, _) =
            link_headloss_and_deriv(&link.kind, flow, fluid, DEFAULT_FLOW_REGULARIZATION_M3_S)?;
        let (velocity, reynolds) = match link.kind {
            LinkKind::Pipe { diameter_m, .. } | LinkKind::Valve { diameter_m, .. } => {
                let area = PI * 0.25 * diameter_m * diameter_m;
                let v = flow / area;
                let re = fluid.density_kg_m3 * v.abs() * diameter_m / fluid.dynamic_viscosity_pa_s;
                (v, re)
            }
            LinkKind::Pump { .. } => (0.0, 0.0),
        };
        link_flows_m3_s.insert(link.id, flow);
        link_velocities_m_s.insert(link.id, velocity);
        link_headlosses_m.insert(link.id, h_l);
        link_reynolds.insert(link.id, reynolds);
    }

    Ok(NetworkSolution {
        node_heads_m,
        node_pressures_pa,
        link_flows_m3_s,
        link_velocities_m_s,
        link_headlosses_m,
        link_reynolds,
        iterations,
        max_residual,
    })
}

fn initial_link_flows(links: &[crate::network::Link]) -> Result<Vec<f64>> {
    let mut flows = Vec::with_capacity(links.len());
    for link in links {
        let q0 = match link.kind {
            LinkKind::Pipe { diameter_m, .. } => {
                INITIAL_PIPE_VELOCITY_M_S * PI * 0.25 * diameter_m * diameter_m
            }
            LinkKind::Valve {
                diameter_m,
                setting,
                ..
            } => {
                if setting == 0.0 {
                    0.0
                } else {
                    INITIAL_PIPE_VELOCITY_M_S * PI * 0.25 * diameter_m * diameter_m
                }
            }
            LinkKind::Pump { curve } => {
                let (a, b, c) = curve.fit_coefficients()?;
                0.5 * (a / b).powf(1.0 / c)
            }
        };
        flows.push(q0);
    }
    Ok(flows)
}

fn node_head_lookup(
    fixed_heads: &HashMap<NodeId, f64>,
    junction_map: &HashMap<NodeId, usize>,
    h_junctions: &[f64],
    id: NodeId,
) -> f64 {
    if let Some(&h) = fixed_heads.get(&id) {
        h
    } else if let Some(&idx) = junction_map.get(&id) {
        h_junctions[idx]
    } else {
        0.0
    }
}

fn tensor_from_f64<R: Runtime<DType = DType>>(
    data: &[f64],
    shape: &[usize],
    dtype: DType,
    device: &R::Device,
) -> Result<Tensor<R>> {
    match dtype {
        DType::F64 => Ok(Tensor::<R>::from_slice(data, shape, device)?),
        DType::F32 => {
            let f32_data: Vec<f32> = data.iter().map(|&v| v as f32).collect();
            Ok(Tensor::<R>::from_slice(&f32_data, shape, device)?)
        }
        other => Err(FluidError::UnsupportedDType(other)),
    }
}

fn tensor_to_f64_vec<R: Runtime<DType = DType>>(tensor: &Tensor<R>) -> Result<Vec<f64>> {
    let contiguous = tensor.contiguous()?;
    match contiguous.dtype() {
        DType::F64 => Ok(contiguous.try_to_vec::<f64>()?),
        DType::F32 => Ok(contiguous
            .try_to_vec::<f32>()?
            .into_iter()
            .map(f64::from)
            .collect()),
        other => Err(FluidError::UnsupportedDType(other)),
    }
}

fn ensure_all_finite(values: &[f64], label: &str) -> Result<()> {
    for (idx, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            return Err(FluidError::SingularSystem(format!(
                "non-finite value in {label} at index {idx}: {val}"
            )));
        }
    }
    Ok(())
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).abs())
        .fold(0.0_f64, f64::max)
}

fn max_abs(values: &[f64]) -> f64 {
    values.iter().map(|&v| v.abs()).fold(0.0_f64, f64::max)
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use numr::dtype::DType;

    use super::{GgaConfig, solve_pipe_network_cpu};
    use crate::error::{FluidError, Result};
    use crate::hydraulics::{darcy_weisbach_headloss, hazen_williams_headloss};
    use crate::network::{FrictionFormula, LinkId, NodeId, PipeNetwork, PumpCurve};

    #[test]
    fn single_pipe_reservoir_to_junction_matches_analytical_hw_and_dw() -> Result<()> {
        let q = 0.04;
        let len = 250.0;
        let diam = 0.15;
        let k_minor = 1.2;
        let head_res = 60.0;
        let elev_junc = 10.0;

        // Hazen-Williams case
        let mut net_hw = PipeNetwork::new();
        net_hw.add_reservoir(NodeId(1), head_res)?;
        net_hw.add_junction(NodeId(2), elev_junc, q)?;
        net_hw.add_pipe(
            LinkId(1),
            NodeId(1),
            NodeId(2),
            len,
            diam,
            k_minor,
            FrictionFormula::HazenWilliams { c_factor: 130.0 },
        )?;

        let cfg = GgaConfig::default();
        let sol_hw = solve_pipe_network_cpu(&net_hw, &cfg)?;
        let (hf_expected, _) = hazen_williams_headloss(q, len, diam, 130.0, k_minor)?;
        let v_expected = q / (PI * 0.25 * diam * diam);

        assert!((sol_hw.link_flow_m3_s(LinkId(1))? - q).abs() < 1.0e-12);
        assert!((sol_hw.link_velocity_m_s(LinkId(1))? - v_expected).abs() < 1.0e-10);
        assert!((sol_hw.link_headloss_m(LinkId(1))? - hf_expected).abs() < 1.0e-10);
        assert!((sol_hw.node_head_m(NodeId(2))? - (head_res - hf_expected)).abs() < 1.0e-10);

        // Darcy-Weisbach case
        let mut net_dw = PipeNetwork::new();
        net_dw.add_reservoir(NodeId(1), head_res)?;
        net_dw.add_junction(NodeId(2), elev_junc, q)?;
        net_dw.add_pipe(
            LinkId(1),
            NodeId(1),
            NodeId(2),
            len,
            diam,
            k_minor,
            FrictionFormula::DarcyWeisbach {
                roughness_m: 4.5e-5,
            },
        )?;

        let sol_dw = solve_pipe_network_cpu(&net_dw, &cfg)?;
        let (hf_dw_expected, _) =
            darcy_weisbach_headloss(q, len, diam, 4.5e-5, k_minor, &cfg.fluid)?;
        assert!((sol_dw.link_flow_m3_s(LinkId(1))? - q).abs() < 1.0e-12);
        assert!((sol_dw.link_headloss_m(LinkId(1))? - hf_dw_expected).abs() < 1.0e-10);
        assert!((sol_dw.node_head_m(NodeId(2))? - (head_res - hf_dw_expected)).abs() < 1.0e-10);
        Ok(())
    }

    fn build_two_loop_network() -> Result<PipeNetwork> {
        // Classic 2-loop Alperovits-Shamir (1977) benchmark network in SI units:
        // Reservoir 1 (210 m) -> Junction 2 -> two closed loops (2-3-5-4-2 and 4-5-7-6-4).
        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 210.0)?;
        net.add_junction(NodeId(2), 150.0, 100.0 / 3600.0)?;
        net.add_junction(NodeId(3), 160.0, 100.0 / 3600.0)?;
        net.add_junction(NodeId(4), 155.0, 120.0 / 3600.0)?;
        net.add_junction(NodeId(5), 150.0, 270.0 / 3600.0)?;
        net.add_junction(NodeId(6), 165.0, 330.0 / 3600.0)?;
        net.add_junction(NodeId(7), 160.0, 200.0 / 3600.0)?;

        let hw = FrictionFormula::HazenWilliams { c_factor: 130.0 };
        let pipes = [
            (1, 1, 2, 0.4572),
            (2, 2, 3, 0.2540),
            (3, 2, 4, 0.4064),
            (4, 4, 5, 0.1016),
            (5, 4, 6, 0.4064),
            (6, 6, 7, 0.2540),
            (7, 3, 5, 0.2540),
            (8, 7, 5, 0.2032),
        ];
        for (id, from, to, diam) in pipes {
            net.add_pipe(LinkId(id), NodeId(from), NodeId(to), 1000.0, diam, 0.0, hw)?;
        }
        Ok(net)
    }

    fn verify_two_loop_conservation(
        net: &PipeNetwork,
        sol: &super::NetworkSolution,
        mass_tol: f64,
        loop_tol: f64,
    ) -> Result<()> {
        for node in net.nodes() {
            if let Some(expected_demand) = match node.kind {
                crate::network::NodeKind::Junction {
                    base_demand_m3_s, ..
                } => Some(base_demand_m3_s),
                _ => None,
            } {
                let mut net_inflow = 0.0;
                for link in net.links() {
                    let q = sol.link_flow_m3_s(link.id)?;
                    if link.to == node.id {
                        net_inflow += q;
                    }
                    if link.from == node.id {
                        net_inflow -= q;
                    }
                }
                assert!(
                    (net_inflow - expected_demand).abs() < mass_tol,
                    "node {} mass balance error: {}",
                    node.id,
                    (net_inflow - expected_demand).abs()
                );
            }
        }

        // Loop 1: 2 -> 3 -> 5 -> 4 -> 2 (pipes: +2, +7, -4, -3)
        let loop1_hf = sol.link_headloss_m(LinkId(2))? + sol.link_headloss_m(LinkId(7))?
            - sol.link_headloss_m(LinkId(4))?
            - sol.link_headloss_m(LinkId(3))?;
        assert!(
            loop1_hf.abs() < loop_tol,
            "loop 1 headloss imbalance: {loop1_hf}"
        );

        // Loop 2: 4 -> 5 -> 7 -> 6 -> 4 (pipes: +4, -8, -6, -5)
        let loop2_hf = sol.link_headloss_m(LinkId(4))?
            - sol.link_headloss_m(LinkId(8))?
            - sol.link_headloss_m(LinkId(6))?
            - sol.link_headloss_m(LinkId(5))?;
        assert!(
            loop2_hf.abs() < loop_tol,
            "loop 2 headloss imbalance: {loop2_hf}"
        );

        Ok(())
    }

    #[test]
    fn two_loop_network_mass_and_energy_conservation_f64_and_f32() -> Result<()> {
        let net = build_two_loop_network()?;

        let sol_f64 = solve_pipe_network_cpu(&net, &GgaConfig::default())?;
        verify_two_loop_conservation(&net, &sol_f64, 1.0e-9, 1.0e-6)?;
        assert!(sol_f64.max_residual < 1.0e-10);

        let cfg_f32 = GgaConfig::for_dtype(DType::F32)?;
        let sol_f32 = solve_pipe_network_cpu(&net, &cfg_f32)?;
        // Check F32 satisfies F32 mass & loop tolerances and matches F64 closely.
        verify_two_loop_conservation(&net, &sol_f32, 1.0e-6, 1.0e-4)?;
        for node in net.nodes() {
            let h64 = sol_f64.node_head_m(node.id)?;
            let h32 = sol_f32.node_head_m(node.id)?;
            assert!(
                (h64 - h32).abs() < 1.0e-3,
                "node {} head F32 parity",
                node.id
            );
        }
        for link in net.links() {
            let q64 = sol_f64.link_flow_m3_s(link.id)?;
            let q32 = sol_f32.link_flow_m3_s(link.id)?;
            assert!(
                (q64 - q32).abs() < 1.0e-5,
                "link {} flow F32 parity",
                link.id
            );
        }
        Ok(())
    }

    #[test]
    fn series_pump_and_pipe_operating_point_matches_analytical_intersection() -> Result<()> {
        // Suction reservoir at 10 m -> Pump -> Junction 2 -> Pipe -> Tank at 25 m (elev 20 + level 5).
        // Pump curve: H_p(Q) = 40 - 10_000 * Q^2.
        // Static lift: H_tank - H_res = 25 - 10 = 15 m.
        // Analytical balance: 40 - 10_000 * Q^2 = 15 + h_f_pipe(Q).
        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 10.0)?;
        net.add_junction(NodeId(2), 10.0, 0.0)?;
        net.add_tank(NodeId(3), 20.0, 5.0, 0.0, 10.0, 5.0)?;

        let curve = PumpCurve::quadratic(40.0, 10_000.0)?;
        net.add_pump(LinkId(1), NodeId(1), NodeId(2), curve)?;
        net.add_pipe(
            LinkId(2),
            NodeId(2),
            NodeId(3),
            300.0,
            0.15,
            0.5,
            FrictionFormula::DarcyWeisbach {
                roughness_m: 4.5e-5,
            },
        )?;

        let cfg = GgaConfig::default();
        let sol = solve_pipe_network_cpu(&net, &cfg)?;
        let q_pump = sol.link_flow_m3_s(LinkId(1))?;
        let q_pipe = sol.link_flow_m3_s(LinkId(2))?;
        assert!((q_pump - q_pipe).abs() < 1.0e-11);
        assert!(q_pump > 0.0);

        let pump_gain = curve.head_gain_m(q_pump)?;
        let (pipe_hf, _) = darcy_weisbach_headloss(q_pipe, 300.0, 0.15, 4.5e-5, 0.5, &cfg.fluid)?;
        assert!(((10.0 + pump_gain) - (25.0 + pipe_hf)).abs() < 1.0e-9);
        assert!((sol.node_head_m(NodeId(2))? - (10.0 + pump_gain)).abs() < 1.0e-9);
        assert!((sol.link_headloss_m(LinkId(1))? + pump_gain).abs() < 1.0e-9);
        Ok(())
    }

    #[test]
    fn valve_closed_and_dead_end_and_unsupported_dtype_behavior() -> Result<()> {
        // Two reservoirs at 40 m and 20 m connected via junction, open pipe, and closed valve branch.
        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 40.0)?;
        net.add_junction(NodeId(2), 10.0, 0.0)?;
        net.add_reservoir(NodeId(3), 20.0)?;
        net.add_junction(NodeId(4), 10.0, 0.0)?;
        net.add_pipe(
            LinkId(1),
            NodeId(1),
            NodeId(2),
            100.0,
            0.15,
            0.0,
            FrictionFormula::HazenWilliams { c_factor: 130.0 },
        )?;
        net.add_valve(LinkId(2), NodeId(2), NodeId(3), 0.15, 1.0, 0.0)?;
        net.add_pipe(
            LinkId(3),
            NodeId(2),
            NodeId(4),
            50.0,
            0.1,
            0.0,
            FrictionFormula::DarcyWeisbach {
                roughness_m: 1.5e-6,
            },
        )?;

        let sol = solve_pipe_network_cpu(&net, &GgaConfig::default())?;
        assert!(sol.link_flow_m3_s(LinkId(2))?.abs() < 1.0e-6);
        assert!(sol.link_flow_m3_s(LinkId(3))?.abs() < 1.0e-10);
        assert!((sol.node_head_m(NodeId(4))? - sol.node_head_m(NodeId(2))?).abs() < 1.0e-8);

        // Two-reservoir zero-junction network
        let mut no_junc = PipeNetwork::new();
        no_junc.add_reservoir(NodeId(1), 35.0)?;
        no_junc.add_reservoir(NodeId(2), 20.0)?;
        no_junc.add_pipe(
            LinkId(1),
            NodeId(1),
            NodeId(2),
            150.0,
            0.15,
            0.0,
            FrictionFormula::HazenWilliams { c_factor: 130.0 },
        )?;
        let sol_nj = solve_pipe_network_cpu(&no_junc, &GgaConfig::default())?;
        assert!((sol_nj.link_headloss_m(LinkId(1))? - 15.0).abs() < 1.0e-9);

        let bad_cfg = GgaConfig {
            dtype: DType::F16,
            ..GgaConfig::default()
        };
        assert!(matches!(
            solve_pipe_network_cpu(&no_junc, &bad_cfg),
            Err(FluidError::UnsupportedDType(DType::F16))
        ));
        Ok(())
    }

    #[test]
    fn two_loop_darcy_weisbach_network_and_reverse_pipe_sign_conventions() -> Result<()> {
        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 80.0)?;
        net.add_junction(NodeId(2), 10.0, 0.02)?;
        net.add_junction(NodeId(3), 10.0, 0.015)?;
        net.add_junction(NodeId(4), 10.0, 0.025)?;
        net.add_junction(NodeId(5), 10.0, 0.03)?;
        net.add_junction(NodeId(6), 10.0, 0.01)?;
        net.add_junction(NodeId(7), 10.0, 0.02)?;

        let dw = FrictionFormula::DarcyWeisbach {
            roughness_m: 1.5e-4,
        };
        let pipes = [
            (1, 1, 2, 0.25),
            (2, 2, 3, 0.15),
            (3, 2, 4, 0.20),
            (4, 4, 5, 0.12),
            (5, 4, 6, 0.20),
            (6, 6, 7, 0.15),
            (7, 3, 5, 0.15),
            (8, 7, 5, 0.15),
        ];
        for (id, from, to, diam) in pipes {
            net.add_pipe(LinkId(id), NodeId(from), NodeId(to), 200.0, diam, 0.5, dw)?;
        }

        let sol = solve_pipe_network_cpu(&net, &GgaConfig::default())?;
        verify_two_loop_conservation(&net, &sol, 1.0e-9, 1.0e-6)?;

        // Reverse pipe orientation (Junction -> Reservoir) produces negative flow and negative
        // headloss while matching junction head.
        let mut rev = PipeNetwork::new();
        rev.add_reservoir(NodeId(1), 50.0)?;
        rev.add_junction(NodeId(2), 5.0, 0.03)?;
        rev.add_pipe(LinkId(1), NodeId(2), NodeId(1), 100.0, 0.15, 0.0, dw)?;
        let rev_sol = solve_pipe_network_cpu(&rev, &GgaConfig::default())?;
        assert!((rev_sol.link_flow_m3_s(LinkId(1))? + 0.03).abs() < 1.0e-12);
        assert!(rev_sol.link_headloss_m(LinkId(1))? < 0.0);
        assert!(rev_sol.node_head_m(NodeId(2))? < 50.0);
        Ok(())
    }

    #[test]
    fn three_point_pump_with_throttled_valve_solves_operating_point() -> Result<()> {
        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 0.0)?;
        net.add_junction(NodeId(2), 0.0, 0.0)?;
        net.add_junction(NodeId(3), 10.0, 0.0)?;
        net.add_reservoir(NodeId(4), 20.0)?;

        let curve = PumpCurve::three_point((0.0, 45.0), (0.02, 41.0), (0.04, 29.0))?;
        net.add_pump(LinkId(1), NodeId(1), NodeId(2), curve)?;
        net.add_valve(LinkId(2), NodeId(2), NodeId(3), 0.1, 1.5, 0.5)?;
        net.add_pipe(
            LinkId(3),
            NodeId(3),
            NodeId(4),
            100.0,
            0.12,
            0.0,
            FrictionFormula::HazenWilliams { c_factor: 130.0 },
        )?;

        let sol = solve_pipe_network_cpu(&net, &GgaConfig::default())?;
        let q = sol.link_flow_m3_s(LinkId(1))?;
        assert!((q - sol.link_flow_m3_s(LinkId(2))?).abs() < 1.0e-11);
        assert!((q - sol.link_flow_m3_s(LinkId(3))?).abs() < 1.0e-11);
        assert!(q > 0.0 && q < 0.04);

        let h_pump = curve.head_gain_m(q)?;
        let h_valve = sol.link_headloss_m(LinkId(2))?;
        let h_pipe = sol.link_headloss_m(LinkId(3))?;
        assert!((h_pump - (20.0 + h_valve + h_pipe)).abs() < 1.0e-9);
        assert!(h_valve > 0.0);
        Ok(())
    }
}
