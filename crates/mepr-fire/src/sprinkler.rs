//! Sprinkler head discharge physics, remote-area hydraulic solver on `numr::Runtime`, and
//! water-supply evaluation.

use std::collections::{HashMap, HashSet};

use mepr_fluid::{
    FluidError, GRAVITY_M_S2, GgaConfig, Link, NetworkSolution, Node, NodeId, NodeKind,
    PipeNetwork, solve_pipe_network,
};
use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ActivationOps, BinaryOps, MatmulOps, ScalarOps, TensorOps, UnaryOps};
use numr::runtime::cpu::{CpuDevice, CpuRuntime};
use numr::runtime::{Runtime, RuntimeClient};
use numr::tensor::Tensor;

use crate::error::{FireError, Result, check_finite, check_non_negative, check_positive};
use crate::hazard::HazardClassSpec;

const PA_PER_BAR: f64 = 100_000.0;
const L_MIN_PER_M3_S: f64 = 60_000.0;
const MAX_SUPPLY_HEAD_M: f64 = 10_000.0;
const MIN_SUPPLY_HEAD_M: f64 = -1_000.0;

/// Active fire sprinkler nozzle specification in metric units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SprinklerHead {
    /// Junction identifier in [`PipeNetwork`] where this sprinkler discharges.
    pub node_id: NodeId,
    /// Metric discharge coefficient `K` in `L / (min * bar^0.5)` (`Q = K * sqrt(P)`).
    pub k_factor_metric: f64,
    /// Floor coverage area assigned to this head in `m^2` (`> 0`).
    pub coverage_area_m2: f64,
    /// Head-specific minimum operating gauge pressure in `bar` (`>= 0`).
    pub min_pressure_bar: f64,
}

impl SprinklerHead {
    /// Creates and checks a [`SprinklerHead`].
    pub fn new(
        node_id: NodeId,
        k_factor_metric: f64,
        coverage_area_m2: f64,
        min_pressure_bar: f64,
    ) -> Result<Self> {
        let head = Self {
            node_id,
            k_factor_metric,
            coverage_area_m2,
            min_pressure_bar,
        };
        head.validate()?;
        Ok(head)
    }

    /// Checks that K-factor, coverage area, and minimum pressure are finite and in range.
    pub fn validate(&self) -> Result<()> {
        check_positive(self.k_factor_metric, "k_factor_metric")?;
        check_positive(self.coverage_area_m2, "coverage_area_m2")?;
        check_non_negative(self.min_pressure_bar, "min_pressure_bar")?;
        Ok(())
    }

    /// Computes nozzle discharge in `L/min` at gauge pressure `pressure_bar` (`0.0` if `<= 0`).
    pub fn flow_l_min(&self, pressure_bar: f64) -> Result<f64> {
        self.validate()?;
        check_finite(pressure_bar, "pressure_bar")?;
        if pressure_bar <= 0.0 {
            Ok(0.0)
        } else {
            Ok(self.k_factor_metric * pressure_bar.sqrt())
        }
    }

    /// Computes nozzle discharge in `m^3/s` at gauge pressure `pressure_pa` (`0.0` if `<= 0`).
    pub fn flow_m3_s(&self, pressure_pa: f64) -> Result<f64> {
        self.validate()?;
        check_finite(pressure_pa, "pressure_pa")?;
        if pressure_pa <= 0.0 {
            Ok(0.0)
        } else {
            Ok((self.k_factor_metric / L_MIN_PER_M3_S) * (pressure_pa / PA_PER_BAR).sqrt())
        }
    }

    /// Computes effective required gauge pressure (`bar`) satisfying head minimum, hazard minimum,
    /// and hazard design density over `coverage_area_m2`.
    pub fn required_pressure_bar(&self, hazard: &HazardClassSpec) -> Result<f64> {
        self.validate()?;
        hazard.validate()?;
        let q_density_l_min = hazard.design_density_mm_min * self.coverage_area_m2;
        let p_density_bar = (q_density_l_min / self.k_factor_metric).powi(2);
        Ok(self
            .min_pressure_bar
            .max(hazard.min_operating_pressure_bar)
            .max(p_density_bar))
    }

    fn k_si(&self) -> f64 {
        self.k_factor_metric / (L_MIN_PER_M3_S * PA_PER_BAR.sqrt())
    }
}

/// Hydraulically coupled sprinkler pipe network, active remote-area heads, and design hazard.
#[derive(Debug, Clone, PartialEq)]
pub struct SprinklerSystem {
    /// Underlying pressurized pipe network (tree, looped, or gridded).
    pub network: PipeNetwork,
    /// Water supply node identifier (reservoir, tank, or pump discharge node).
    pub supply_node: NodeId,
    /// Hydraulically active sprinkler heads in the remote design area.
    pub active_heads: Vec<SprinklerHead>,
    /// Fire hazard classification governing design density, minimum pressure, and hose allowance.
    pub hazard: HazardClassSpec,
    /// Optional junction node where `hazard.hose_stream_allowance_l_min` discharges inside the pipe
    /// network; when `None`, hose allowance adds only to `total_demand_l_min`.
    pub hose_allowance_node: Option<NodeId>,
}

impl SprinklerSystem {
    /// Creates and checks a [`SprinklerSystem`] without an in-network hose demand node.
    pub fn new(
        network: PipeNetwork,
        supply_node: NodeId,
        active_heads: Vec<SprinklerHead>,
        hazard: HazardClassSpec,
    ) -> Result<Self> {
        let system = Self {
            network,
            supply_node,
            active_heads,
            hazard,
            hose_allowance_node: None,
        };
        system.validate()?;
        Ok(system)
    }

    /// Attaches an in-network hose allowance withdrawal node and checks the system.
    pub fn with_hose_allowance_node(mut self, node_id: NodeId) -> Result<Self> {
        self.hose_allowance_node = Some(node_id);
        self.validate()?;
        Ok(self)
    }

    /// Checks pipe network validity, hazard criteria, supply node, active heads, and optional hose
    /// connection node.
    pub fn validate(&self) -> Result<()> {
        self.network.validate()?;
        self.hazard.validate()?;

        if self.network.node(self.supply_node).is_none() {
            return Err(FireError::InvalidInput(format!(
                "supply_node {} does not exist in pipe network",
                self.supply_node
            )));
        }
        if self.active_heads.is_empty() {
            return Err(FireError::InvalidInput(
                "active_heads must contain at least one sprinkler head".to_string(),
            ));
        }

        let mut seen_heads = HashSet::with_capacity(self.active_heads.len());
        for head in &self.active_heads {
            head.validate()?;
            if head.node_id == self.supply_node {
                return Err(FireError::InvalidInput(format!(
                    "sprinkler head node {} cannot equal supply_node {}",
                    head.node_id, self.supply_node
                )));
            }
            if !seen_heads.insert(head.node_id) {
                return Err(FireError::InvalidInput(format!(
                    "duplicate sprinkler head at node {}",
                    head.node_id
                )));
            }
            let node = self.network.node(head.node_id).ok_or_else(|| {
                FireError::InvalidInput(format!(
                    "sprinkler head node {} does not exist in pipe network",
                    head.node_id
                ))
            })?;
            if node.kind.is_fixed_head() {
                return Err(FireError::InvalidInput(format!(
                    "sprinkler head node {} must be a Junction, not a fixed-head node",
                    head.node_id
                )));
            }
        }

        if let Some(hose_node) = self.hose_allowance_node {
            let node = self.network.node(hose_node).ok_or_else(|| {
                FireError::InvalidInput(format!(
                    "hose_allowance_node {} does not exist in pipe network",
                    hose_node
                ))
            })?;
            if hose_node != self.supply_node && node.kind.is_fixed_head() {
                return Err(FireError::InvalidInput(format!(
                    "hose_allowance_node {} must be a Junction or supply_node",
                    hose_node
                )));
            }
        }

        Ok(())
    }
}

/// Configuration for the coupled sprinkler emitter and supply-head solver.
#[derive(Debug, Clone, PartialEq)]
pub struct FireSolverConfig {
    /// Floating-point tensor dtype (`DType::F64` or `DType::F32`).
    pub dtype: DType,
    /// Maximum iterations for each outer emitter loop and supply-head root search (`>= 1`).
    pub max_outer_iterations: usize,
    /// Convergence tolerance on nodal emitter pressure residual in `Pa` (`> 0`).
    pub pressure_tol_pa: f64,
    /// Inner pipe-network GGA solver config.
    pub gga: GgaConfig,
}

impl Default for FireSolverConfig {
    fn default() -> Self {
        Self {
            dtype: DType::F64,
            max_outer_iterations: 80,
            pressure_tol_pa: 5.0e-3,
            gga: GgaConfig::default(),
        }
    }
}

impl FireSolverConfig {
    /// Returns recommended fire solver tolerances for `dtype` (`DType::F64` or `DType::F32`).
    pub fn for_dtype(dtype: DType) -> Result<Self> {
        match dtype {
            DType::F64 => Ok(Self::default()),
            DType::F32 => Ok(Self {
                dtype,
                max_outer_iterations: 80,
                pressure_tol_pa: 20.0,
                gga: GgaConfig::for_dtype(DType::F32)?,
            }),
            other => Err(FireError::Fluid(FluidError::UnsupportedDType(other))),
        }
    }

    /// Checks iteration count, positive tolerance, and GGA config.
    pub fn validate(&self) -> Result<()> {
        if self.max_outer_iterations == 0 {
            return Err(FireError::InvalidInput(
                "max_outer_iterations must be >= 1".to_string(),
            ));
        }
        check_positive(self.pressure_tol_pa, "pressure_tol_pa")?;
        self.gga.validate()?;
        Ok(())
    }

    fn effective_gga(&self) -> Result<GgaConfig> {
        let mut gga = self.gga.clone();
        if gga.dtype != self.dtype {
            gga.dtype = self.dtype;
            if self.dtype == DType::F32 {
                let f32_defaults = GgaConfig::for_dtype(DType::F32)?;
                gga.head_tolerance_m = gga.head_tolerance_m.max(f32_defaults.head_tolerance_m);
                gga.flow_tolerance_m3_s = gga
                    .flow_tolerance_m3_s
                    .max(f32_defaults.flow_tolerance_m3_s);
            }
        }
        gga.validate()?;
        Ok(gga)
    }
}

/// Hydraulic operating summary for one active sprinkler head.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HeadResult {
    /// Node identifier of this sprinkler head.
    pub node_id: NodeId,
    /// Gauge pressure at this sprinkler head in `bar`.
    pub pressure_bar: f64,
    /// Actual sprinkler discharge in `L/min`.
    pub flow_l_min: f64,
    /// Delivered water application density over `coverage_area_m2` in `mm/min`.
    pub delivered_density_mm_min: f64,
    /// `true` when both pressure and delivered density meet hazard and head minimums.
    pub meets_minimum: bool,
}

/// Minimum required supply operating point and balanced remote-area hydraulic solution.
#[derive(Debug, Clone, PartialEq)]
pub struct SprinklerSolution {
    /// Minimum total hydraulic head (`m`) at `supply_node` so every active head meets minimum
    /// operating pressure and design density.
    pub required_supply_head_m: f64,
    /// Supply gauge pressure (`bar`) at `supply_node` elevation (datum `0.0 m` for `Reservoir`).
    pub required_supply_pressure_bar: f64,
    /// Sum of discharges across all active sprinkler heads (`L/min`).
    pub total_sprinkler_flow_l_min: f64,
    /// Total system flow demand (`total_sprinkler_flow_l_min + hose_stream_allowance_l_min`).
    pub total_demand_l_min: f64,
    /// Most hydraulically remote sprinkler head (minimum pressure margin above required pressure).
    pub most_remote_head: NodeId,
    /// Per-head hydraulic results in `active_heads` order.
    pub head_results: Vec<HeadResult>,
    /// Underlying converged pipe network solution at `required_supply_head_m`.
    pub network_solution: NetworkSolution,
    /// Number of supply-head outer search evaluations executed.
    pub outer_iterations: usize,
}

/// Pass/fail hydraulic evaluation of a candidate supply head against the sprinkler system.
#[derive(Debug, Clone, PartialEq)]
pub struct SupplyEvaluation {
    /// Evaluated total hydraulic head (`m`) imposed at `supply_node`.
    pub supply_head_m: f64,
    /// Supply gauge pressure (`bar`) at `supply_node` elevation (datum `0.0 m` for `Reservoir`).
    pub supply_pressure_bar: f64,
    /// `true` when every active sprinkler head meets its minimum pressure and density criteria.
    pub passed: bool,
    /// Minimum pressure margin `min_i (P_i - P_req_i)` in `bar` (`>= 0` on pass, `< 0` on fail).
    pub pressure_margin_bar: f64,
    /// Active head with the smallest pressure margin above its required pressure.
    pub limiting_head: NodeId,
    /// Sum of discharges across all active sprinkler heads (`L/min`).
    pub total_sprinkler_flow_l_min: f64,
    /// Total demand (`total_sprinkler_flow_l_min + hose_stream_allowance_l_min`).
    pub total_demand_l_min: f64,
    /// Per-head hydraulic results in `active_heads` order.
    pub head_results: Vec<HeadResult>,
    /// Underlying converged pipe network solution at `supply_head_m`.
    pub network_solution: NetworkSolution,
    /// Number of coupled emitter outer iterations executed.
    pub outer_iterations: usize,
}

impl SupplyEvaluation {
    /// Returns `Ok(())` when `passed` is `true`, or [`FireError::InsufficientPressure`] naming the
    /// limiting head and deficit.
    pub fn ensure_passed(&self) -> Result<()> {
        if self.passed {
            Ok(())
        } else {
            Err(FireError::InsufficientPressure(format!(
                "supply head {:.3} m ({:.3} bar) fails at limiting head {} with margin {:.4} bar",
                self.supply_head_m,
                self.supply_pressure_bar,
                self.limiting_head,
                self.pressure_margin_bar
            )))
        }
    }
}

struct PreparedSystem<R: Runtime> {
    base_nodes: Vec<Node>,
    base_links: Vec<Link>,
    supply_idx: usize,
    supply_elevation_m: f64,
    initial_supply_head_m: f64,
    head_node_indices: Vec<usize>,
    head_orig_demands_m3_s: Vec<f64>,
    head_elevs_m: Vec<f64>,
    head_ids: Vec<NodeId>,
    coverage_areas_m2: Vec<f64>,
    k_si: Vec<f64>,
    p_req_pa: Vec<f64>,
    q_req_m3_s: Vec<f64>,
    hose_l_min: f64,
    gamma: f64,
    k_metric_tensor: Tensor<R>,
}

struct EmitterEval {
    net_sol: NetworkSolution,
    p_pa: Vec<f64>,
    q_emit: Vec<f64>,
    f_vec: Vec<f64>,
    f_norm: f64,
}

struct AcceptedStep {
    q: Vec<f64>,
    eval: EmitterEval,
    pr_norm: f64,
    used_broyden: bool,
}

struct CoupledSolveOutput {
    net_sol: NetworkSolution,
    q_m3_s: Vec<f64>,
    p_pa: Vec<f64>,
    h_inv: Vec<f64>,
    emitter_iters: usize,
}

impl<R: Runtime<DType = DType>> PreparedSystem<R>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    fn new(
        client: &R::Client,
        system: &SprinklerSystem,
        gga: &GgaConfig,
        dtype: DType,
    ) -> Result<Self> {
        let mut base_nodes = system.network.nodes().to_vec();
        let base_links = system.network.links().to_vec();

        let mut index_by_id = HashMap::with_capacity(base_nodes.len());
        for (idx, node) in base_nodes.iter().enumerate() {
            index_by_id.insert(node.id, idx);
        }

        let supply_idx = *index_by_id.get(&system.supply_node).ok_or_else(|| {
            FireError::InvalidInput(format!("unknown supply_node {}", system.supply_node))
        })?;
        let supply_node_kind = base_nodes[supply_idx].kind;
        let supply_elevation_m = match supply_node_kind {
            NodeKind::Junction { elevation_m, .. } | NodeKind::Tank { elevation_m, .. } => {
                elevation_m
            }
            NodeKind::Reservoir { .. } => 0.0,
        };
        let initial_supply_head_m = supply_node_kind
            .fixed_head_m()
            .unwrap_or(supply_elevation_m);

        let hose_l_min = system.hazard.hose_stream_allowance_l_min;
        if let Some(hose_id) = system.hose_allowance_node {
            let hose_idx = *index_by_id.get(&hose_id).ok_or_else(|| {
                FireError::InvalidInput(format!("unknown hose_allowance_node {hose_id}"))
            })?;
            if let NodeKind::Junction {
                elevation_m,
                base_demand_m3_s,
            } = base_nodes[hose_idx].kind
            {
                base_nodes[hose_idx].kind = NodeKind::Junction {
                    elevation_m,
                    base_demand_m3_s: base_demand_m3_s + hose_l_min / L_MIN_PER_M3_S,
                };
            }
        }

        let m = system.active_heads.len();
        let mut head_node_indices = Vec::with_capacity(m);
        let mut head_orig_demands_m3_s = Vec::with_capacity(m);
        let mut head_elevs_m = Vec::with_capacity(m);
        let mut head_ids = Vec::with_capacity(m);
        let mut coverage_areas_m2 = Vec::with_capacity(m);
        let mut k_metric = Vec::with_capacity(m);
        let mut k_si = Vec::with_capacity(m);
        let mut p_req_pa = Vec::with_capacity(m);
        let mut q_req_m3_s = Vec::with_capacity(m);

        for head in &system.active_heads {
            let idx = *index_by_id.get(&head.node_id).ok_or_else(|| {
                FireError::InvalidInput(format!("unknown head node {}", head.node_id))
            })?;
            let (elevation_m, base_demand_m3_s) = match base_nodes[idx].kind {
                NodeKind::Junction {
                    elevation_m,
                    base_demand_m3_s,
                } => (elevation_m, base_demand_m3_s),
                _ => {
                    return Err(FireError::InvalidInput(format!(
                        "sprinkler head node {} must be a Junction",
                        head.node_id
                    )));
                }
            };
            let req_bar = head.required_pressure_bar(&system.hazard)?;
            let req_pa = req_bar * PA_PER_BAR;
            let req_q = head.flow_m3_s(req_pa)?;

            head_node_indices.push(idx);
            head_orig_demands_m3_s.push(base_demand_m3_s);
            head_elevs_m.push(elevation_m);
            head_ids.push(head.node_id);
            coverage_areas_m2.push(head.coverage_area_m2);
            k_metric.push(head.k_factor_metric);
            k_si.push(head.k_si());
            p_req_pa.push(req_pa);
            q_req_m3_s.push(req_q);
        }

        let gamma = gga.fluid.density_kg_m3 * GRAVITY_M_S2;
        let k_metric_tensor = tensor_from_f64::<R>(&k_metric, &[m, 1], dtype, client.device())?;

        Ok(Self {
            base_nodes,
            base_links,
            supply_idx,
            supply_elevation_m,
            initial_supply_head_m,
            head_node_indices,
            head_orig_demands_m3_s,
            head_elevs_m,
            head_ids,
            coverage_areas_m2,
            k_si,
            p_req_pa,
            q_req_m3_s,
            hose_l_min,
            gamma,
            k_metric_tensor,
        })
    }

    fn head_count(&self) -> usize {
        self.head_ids.len()
    }

    fn run_fixed_demand(
        &self,
        client: &R::Client,
        supply_head_m: f64,
        q_heads_m3_s: &[f64],
        gga: &GgaConfig,
    ) -> Result<NetworkSolution> {
        let mut nodes = self.base_nodes.clone();
        nodes[self.supply_idx].kind = NodeKind::Reservoir {
            total_head_m: supply_head_m,
        };
        for (i, &node_idx) in self.head_node_indices.iter().enumerate() {
            nodes[node_idx].kind = NodeKind::Junction {
                elevation_m: self.head_elevs_m[i],
                base_demand_m3_s: self.head_orig_demands_m3_s[i] + q_heads_m3_s[i],
            };
        }
        let net = PipeNetwork::from_parts(nodes, self.base_links.clone())?;
        Ok(solve_pipe_network::<R>(client, &net, gga)?)
    }

    fn eval_network_and_emitters(
        &self,
        client: &R::Client,
        supply_head_m: f64,
        q_m3_s: &[f64],
        gga: &GgaConfig,
        dtype: DType,
    ) -> Result<EmitterEval> {
        let net_sol = self.run_fixed_demand(client, supply_head_m, q_m3_s, gga)?;
        let m = self.head_count();
        let mut p_pa = Vec::with_capacity(m);
        let mut p_bar = Vec::with_capacity(m);
        for &id in &self.head_ids {
            let p = net_sol.node_pressure_pa(id)?;
            p_pa.push(p);
            p_bar.push(p / PA_PER_BAR);
        }

        let p_bar_t = tensor_from_f64::<R>(&p_bar, &[m, 1], dtype, client.device())?;
        let p_pos_t = client.relu(&p_bar_t)?;
        let p_sqrt_t = client.sqrt(&p_pos_t)?;
        let q_emit_l_min_t = client.mul(&self.k_metric_tensor, &p_sqrt_t)?;
        let q_emit_m3_s_t = client.mul_scalar(&q_emit_l_min_t, 1.0 / L_MIN_PER_M3_S)?;
        let q_emit = tensor_to_f64_vec::<R>(&q_emit_m3_s_t)?;

        let mut f_vec = Vec::with_capacity(m);
        let mut norm_sq = 0.0;
        for i in 0..m {
            let diff = q_m3_s[i] - q_emit[i];
            f_vec.push(diff);
            norm_sq += diff * diff;
        }
        Ok(EmitterEval {
            net_sol,
            p_pa,
            q_emit,
            f_vec,
            f_norm: norm_sq.sqrt(),
        })
    }

    fn pressure_residual_norm(&self, q_m3_s: &[f64], p_pa: &[f64]) -> f64 {
        let mut sum_sq = 0.0;
        for i in 0..self.head_count() {
            if p_pa[i] <= 0.0 && q_m3_s[i] <= 1.0e-12 {
                continue;
            }
            let p_noz = (q_m3_s[i] / self.k_si[i]).powi(2);
            let dp = p_pa[i] - p_noz;
            sum_sq += dp * dp;
        }
        sum_sq.sqrt()
    }

    fn is_converged(
        &self,
        q_m3_s: &[f64],
        p_pa: &[f64],
        q_emit_m3_s: &[f64],
        config: &FireSolverConfig,
    ) -> bool {
        for i in 0..self.head_count() {
            if p_pa[i] <= 0.0 && q_m3_s[i] <= 1.0e-12 {
                continue;
            }
            let p_nozzle = (q_m3_s[i] / self.k_si[i]).powi(2);
            let dp = (p_pa[i] - p_nozzle).abs();
            let dq = (q_m3_s[i] - q_emit_m3_s[i]).abs();
            let flow_tol = match config.dtype {
                DType::F64 => 1.0e-9_f64.max(1.0e-7 * q_emit_m3_s[i]),
                DType::F32 => 1.0e-6_f64.max(1.0e-4 * q_emit_m3_s[i]),
                _ => 1.0e-9,
            };
            if dp > config.pressure_tol_pa || dq > flow_tol {
                return false;
            }
        }
        true
    }

    fn solve_coupled_emitters(
        &self,
        client: &R::Client,
        supply_head_m: f64,
        config: &FireSolverConfig,
        gga: &GgaConfig,
        warm_q: Option<&[f64]>,
        warm_h_inv: Option<&[f64]>,
    ) -> Result<CoupledSolveOutput> {
        let m = self.head_count();
        let (mut q, mut current, mut h_inv, mut evals) = if let Some(q_seed) = warm_q {
            let q0: Vec<f64> = q_seed.iter().map(|&v| v.max(0.0)).collect();
            let ev0 =
                self.eval_network_and_emitters(client, supply_head_m, &q0, gga, config.dtype)?;
            let h0 = match warm_h_inv {
                Some(h) if h.len() == m * m => h.to_vec(),
                _ => scaled_identity(m, 0.5),
            };
            (q0, ev0, h0, 1usize)
        } else {
            let q_zero = vec![0.0; m];
            let stat =
                self.eval_network_and_emitters(client, supply_head_m, &q_zero, gga, config.dtype)?;
            if stat.p_pa.iter().all(|&p| p <= 0.0)
                || self.is_converged(&q_zero, &stat.p_pa, &stat.q_emit, config)
            {
                return Ok(CoupledSolveOutput {
                    net_sol: stat.net_sol,
                    q_m3_s: q_zero,
                    p_pa: stat.p_pa,
                    h_inv: scaled_identity(m, 1.0),
                    emitter_iters: 1,
                });
            }

            let mut alpha = 0.5;
            let mut q0: Vec<f64> = stat.q_emit.iter().map(|&v| alpha * v).collect();
            let mut probe =
                self.eval_network_and_emitters(client, supply_head_m, &q0, gga, config.dtype)?;
            let mut count = 2usize;

            for _ in 0..16 {
                let dropped_negative = (0..m).any(|i| stat.p_pa[i] > 0.0 && probe.p_pa[i] <= 0.0);
                if !dropped_negative || alpha <= 1.0e-4 {
                    break;
                }
                alpha *= 0.5;
                q0 = stat.q_emit.iter().map(|&v| alpha * v).collect();
                probe =
                    self.eval_network_and_emitters(client, supply_head_m, &q0, gga, config.dtype)?;
                count += 1;
            }

            let mut h0 = vec![0.0; m * m];
            for i in 0..m {
                let dp_drop = (stat.p_pa[i] - probe.p_pa[i]).max(0.0);
                let sigma = if probe.p_pa[i] > 0.0 {
                    0.926 * dp_drop / probe.p_pa[i].max(100.0)
                } else {
                    1.0
                };
                h0[i * m + i] = 1.0 / (1.0 + sigma.min(1.0e10));
            }
            (q0, probe, h0, count)
        };

        let mut pr_norm = self.pressure_residual_norm(&q, &current.p_pa);
        for iter in 0..config.max_outer_iterations {
            if self.is_converged(&q, &current.p_pa, &current.q_emit, config) {
                for i in 0..m {
                    if current.p_pa[i] <= 0.0 {
                        q[i] = 0.0;
                    }
                }
                return Ok(CoupledSolveOutput {
                    net_sol: current.net_sol,
                    q_m3_s: q,
                    p_pa: current.p_pa,
                    h_inv,
                    emitter_iters: evals.max(iter + 1),
                });
            }

            let h_inv_t = tensor_from_f64::<R>(&h_inv, &[m, m], config.dtype, client.device())?;
            let f_t = tensor_from_f64::<R>(&current.f_vec, &[m, 1], config.dtype, client.device())?;
            let step_t = client.matmul(&h_inv_t, &f_t)?;
            let step_host = tensor_to_f64_vec::<R>(&step_t)?;

            let mut accepted: Option<AcceptedStep> = None;

            for shift in 0..22 {
                let lambda = 0.5_f64.powi(shift);
                let q_trial: Vec<f64> = (0..m)
                    .map(|i| (q[i] - lambda * step_host[i]).max(0.0))
                    .collect();
                if q_trial
                    .iter()
                    .zip(q.iter())
                    .all(|(&a, &b)| (a - b).abs() == 0.0)
                {
                    continue;
                }
                let trial = self.eval_network_and_emitters(
                    client,
                    supply_head_m,
                    &q_trial,
                    gga,
                    config.dtype,
                )?;
                evals += 1;
                let overshot_dry = (0..m)
                    .any(|i| current.p_pa[i] > 0.0 && trial.p_pa[i] <= 0.0 && q_trial[i] > q[i]);
                let pr_t = self.pressure_residual_norm(&q_trial, &trial.p_pa);
                if self.is_converged(&q_trial, &trial.p_pa, &trial.q_emit, config)
                    || (!overshot_dry && trial.f_norm < current.f_norm * (1.0 - 1.0e-5 * lambda))
                    || pr_t < pr_norm * (1.0 - 1.0e-5 * lambda)
                {
                    accepted = Some(AcceptedStep {
                        q: q_trial,
                        eval: trial,
                        pr_norm: pr_t,
                        used_broyden: true,
                    });
                    break;
                }
            }

            if accepted.is_none() {
                let omega_base = average_diag(&h_inv, m).clamp(1.0e-5, 0.8);
                for shift in 0..22 {
                    let lam = omega_base * 0.5_f64.powi(shift);
                    let q_trial: Vec<f64> = (0..m)
                        .map(|i| (q[i] - lam * current.f_vec[i]).max(0.0))
                        .collect();
                    let trial = self.eval_network_and_emitters(
                        client,
                        supply_head_m,
                        &q_trial,
                        gga,
                        config.dtype,
                    )?;
                    evals += 1;
                    let overshot_dry = (0..m).any(|i| {
                        current.p_pa[i] > 0.0 && trial.p_pa[i] <= 0.0 && q_trial[i] > q[i]
                    });
                    let pr_t = self.pressure_residual_norm(&q_trial, &trial.p_pa);
                    if self.is_converged(&q_trial, &trial.p_pa, &trial.q_emit, config)
                        || (!overshot_dry && trial.f_norm <= current.f_norm)
                        || pr_t <= pr_norm
                    {
                        set_scaled_identity(&mut h_inv, m, lam.max(1.0e-5));
                        accepted = Some(AcceptedStep {
                            q: q_trial,
                            eval: trial,
                            pr_norm: pr_t,
                            used_broyden: false,
                        });
                        break;
                    }
                }
            }

            let Some(step) = accepted else {
                return Err(FireError::DidNotConverge(format!(
                    "coupled emitter solver stalled at supply_head_m={supply_head_m:.4} (flow residual {:.3e} m^3/s)",
                    current.f_norm
                )));
            };

            if step.used_broyden {
                update_good_broyden(&mut h_inv, m, &q, &step.q, &current.f_vec, &step.eval.f_vec);
            }

            q = step.q;
            current = step.eval;
            pr_norm = step.pr_norm;
        }

        if self.is_converged(&q, &current.p_pa, &current.q_emit, config) {
            for i in 0..m {
                if current.p_pa[i] <= 0.0 {
                    q[i] = 0.0;
                }
            }
            return Ok(CoupledSolveOutput {
                net_sol: current.net_sol,
                q_m3_s: q,
                p_pa: current.p_pa,
                h_inv,
                emitter_iters: evals,
            });
        }

        Err(FireError::DidNotConverge(format!(
            "coupled emitter solver exceeded {} outer iterations at supply_head_m={supply_head_m:.4} (flow residual {:.3e} m^3/s)",
            config.max_outer_iterations, current.f_norm
        )))
    }

    fn min_margin_pa(&self, p_pa: &[f64]) -> (f64, NodeId) {
        let mut best_margin = f64::INFINITY;
        let mut worst_node = self.head_ids[0];
        for i in 0..self.head_count() {
            let margin = p_pa[i] - self.p_req_pa[i];
            if margin < best_margin {
                best_margin = margin;
                worst_node = self.head_ids[i];
            }
        }
        (best_margin, worst_node)
    }

    fn build_head_results(
        &self,
        p_pa: &[f64],
        q_m3_s: &[f64],
        pass_tol_pa: f64,
    ) -> Vec<HeadResult> {
        let m = self.head_count();
        let mut results = Vec::with_capacity(m);
        for i in 0..m {
            let flow_l_min = q_m3_s[i] * L_MIN_PER_M3_S;
            let delivered_density_mm_min = flow_l_min / self.coverage_areas_m2[i];
            let meets_minimum = p_pa[i] + pass_tol_pa >= self.p_req_pa[i];
            results.push(HeadResult {
                node_id: self.head_ids[i],
                pressure_bar: p_pa[i] / PA_PER_BAR,
                flow_l_min,
                delivered_density_mm_min,
                meets_minimum,
            });
        }
        results
    }
}

/// Solves for the exact minimum supply head (`required_supply_head_m`) and balanced remote-area
/// hydraulics on `numr::Runtime`.
///
/// Couples sprinkler emitter discharge `Q_i = K_i * sqrt(max(P_i, 0))` with
/// `mepr_fluid::solve_pipe_network` and locates the minimum `H_supply` satisfying
/// `min_i (P_i - P_req_i) = 0` via safeguarded bracketed secant and bisection.
pub fn solve_sprinkler_system<R: Runtime<DType = DType>>(
    client: &R::Client,
    system: &SprinklerSystem,
    config: &FireSolverConfig,
) -> Result<SprinklerSolution>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    if !matches!(config.dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(config.dtype) {
        return Err(FireError::Fluid(FluidError::UnsupportedDType(config.dtype)));
    }
    config.validate()?;
    system.validate()?;
    let gga = config.effective_gga()?;
    let prep = PreparedSystem::<R>::new(client, system, &gga, config.dtype)?;

    // Smart initial supply head estimate: solve once with fixed required head demands.
    let h_ref = prep.initial_supply_head_m;
    let seed_sol = prep.run_fixed_demand(client, h_ref, &prep.q_req_m3_s, &gga)?;
    let mut max_deficit_m = f64::NEG_INFINITY;
    for i in 0..prep.head_count() {
        let h_actual = seed_sol.node_head_m(prep.head_ids[i])?;
        let h_target = prep.head_elevs_m[i] + prep.p_req_pa[i] / prep.gamma;
        let deficit = h_target - h_actual;
        if deficit > max_deficit_m {
            max_deficit_m = deficit;
        }
    }
    let h_est = (h_ref + max_deficit_m).clamp(MIN_SUPPLY_HEAD_M, MAX_SUPPLY_HEAD_M);

    let mut warm_q: Option<Vec<f64>> = Some(prep.q_req_m3_s.clone());
    let mut warm_h_inv: Option<Vec<f64>> = None;
    let mut outer_evals = 0usize;

    let mut eval_at = |h_supply: f64,
                       wq: &mut Option<Vec<f64>>,
                       wh: &mut Option<Vec<f64>>|
     -> Result<(f64, CoupledSolveOutput)> {
        let out = prep.solve_coupled_emitters(
            client,
            h_supply,
            config,
            &gga,
            wq.as_deref(),
            wh.as_deref(),
        )?;
        *wq = Some(out.q_m3_s.clone());
        *wh = Some(out.h_inv.clone());
        outer_evals += 1;
        let (margin, _) = prep.min_margin_pa(&out.p_pa);
        Ok((margin, out))
    };

    let (m_est, out_est) = eval_at(h_est, &mut warm_q, &mut warm_h_inv)?;
    if (0.0..=config.pressure_tol_pa).contains(&m_est) {
        return Ok(finalize_solution(
            &prep,
            h_est,
            out_est,
            outer_evals,
            config,
        ));
    }

    // Bracket [h_lo, h_hi] such that m_lo < 0.0 <= m_hi.
    let (mut h_lo, mut m_lo, mut h_hi, mut m_hi, mut out_hi);
    if m_est < 0.0 {
        h_lo = h_est;
        m_lo = m_est;
        let mut step =
            ((-m_est / prep.gamma) * 1.5).max(0.25 * config.pressure_tol_pa / prep.gamma);
        let mut found = None;
        for _ in 0..40 {
            let h_cand = h_lo + step;
            if h_cand > MAX_SUPPLY_HEAD_M {
                break;
            }
            let (m_cand, out_cand) = eval_at(h_cand, &mut warm_q, &mut warm_h_inv)?;
            if m_cand >= 0.0 {
                found = Some((h_cand, m_cand, out_cand));
                break;
            }
            h_lo = h_cand;
            m_lo = m_cand;
            step = (step * 2.0).max(0.5);
        }
        let Some((hh, mh, oh)) = found else {
            return Err(FireError::InsufficientPressure(format!(
                "unable to reach required sprinkler operating pressure below {MAX_SUPPLY_HEAD_M:.1} m supply head"
            )));
        };
        h_hi = hh;
        m_hi = mh;
        out_hi = oh;
    } else {
        h_hi = h_est;
        m_hi = m_est;
        out_hi = out_est;
        let mut step = ((m_est / prep.gamma) * 1.5).max(0.25 * config.pressure_tol_pa / prep.gamma);
        let mut found = None;
        for _ in 0..40 {
            let h_cand = h_hi - step;
            if h_cand < MIN_SUPPLY_HEAD_M {
                break;
            }
            let (m_cand, out_cand) = eval_at(h_cand, &mut warm_q, &mut warm_h_inv)?;
            if m_cand < 0.0 {
                found = Some((h_cand, m_cand));
                break;
            }
            h_hi = h_cand;
            m_hi = m_cand;
            out_hi = out_cand;
            step = (step * 2.0).max(0.5);
        }
        let Some((hl, ml)) = found else {
            return Err(FireError::InvalidInput(
                "sprinkler network stays above required pressure regardless of supply_node head"
                    .to_string(),
            ));
        };
        h_lo = hl;
        m_lo = ml;
    }

    // Safeguarded Illinois secant + bisection on [h_lo, h_hi] with m_lo < 0 <= m_hi.
    let mut weight_lo = 1.0_f64;
    let mut weight_hi = 1.0_f64;
    let mut stall_lo = 0usize;
    let mut stall_hi = 0usize;
    let mut prev_width = h_hi - h_lo;

    for iter in 0..config.max_outer_iterations {
        let head_tol_m = 0.25 * config.pressure_tol_pa / prep.gamma;
        if m_hi <= config.pressure_tol_pa || (h_hi - h_lo) <= head_tol_m {
            return Ok(finalize_solution(&prep, h_hi, out_hi, outer_evals, config));
        }

        let f_lo = weight_lo * m_lo;
        let f_hi = weight_hi * m_hi;
        let denom = f_hi - f_lo;
        let secant_cand = if denom > 0.0 {
            h_hi - f_hi * (h_hi - h_lo) / denom
        } else {
            0.5 * (h_lo + h_hi)
        };

        let margin = 0.02 * (h_hi - h_lo);
        let force_bisect = iter % 4 == 3 && (h_hi - h_lo) > 0.5 * prev_width;
        let h_mid = if !force_bisect
            && secant_cand.is_finite()
            && secant_cand >= h_lo + margin
            && secant_cand <= h_hi - margin
        {
            secant_cand
        } else {
            0.5 * (h_lo + h_hi)
        };

        if iter % 4 == 0 {
            prev_width = h_hi - h_lo;
        }

        let (m_mid, out_mid) = eval_at(h_mid, &mut warm_q, &mut warm_h_inv)?;
        if m_mid >= 0.0 {
            h_hi = h_mid;
            m_hi = m_mid;
            out_hi = out_mid;
            weight_hi = 1.0;
            stall_hi = 0;
            stall_lo += 1;
            if stall_lo >= 2 {
                weight_lo *= 0.5;
            }
        } else {
            h_lo = h_mid;
            m_lo = m_mid;
            weight_lo = 1.0;
            stall_lo = 0;
            stall_hi += 1;
            if stall_hi >= 2 {
                weight_hi *= 0.5;
            }
        }
    }

    let head_tol_m = 0.25 * config.pressure_tol_pa / prep.gamma;
    if m_hi <= config.pressure_tol_pa || (h_hi - h_lo) <= head_tol_m {
        return Ok(finalize_solution(&prep, h_hi, out_hi, outer_evals, config));
    }

    Err(FireError::DidNotConverge(format!(
        "supply-head search did not converge in {} iterations (bracket [{h_lo:.4}, {h_hi:.4}] m, margin {m_hi:.3e} Pa)",
        config.max_outer_iterations
    )))
}

/// Convenience CPU wrapper around [`solve_sprinkler_system`] using [`CpuRuntime`].
pub fn solve_sprinkler_system_cpu(
    system: &SprinklerSystem,
    config: &FireSolverConfig,
) -> Result<SprinklerSolution> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    solve_sprinkler_system::<CpuRuntime>(&client, system, config)
}

/// Evaluates an existing water supply head (`supply_head_m`) against the sprinkler network and
/// returns pass/fail compliance and pressure margin on `numr::Runtime`.
pub fn evaluate_supply_curve<R: Runtime<DType = DType>>(
    client: &R::Client,
    system: &SprinklerSystem,
    supply_head_m: f64,
    config: &FireSolverConfig,
) -> Result<SupplyEvaluation>
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    if !matches!(config.dtype, DType::F64 | DType::F32) || !R::computes_float_dtype(config.dtype) {
        return Err(FireError::Fluid(FluidError::UnsupportedDType(config.dtype)));
    }
    check_finite(supply_head_m, "supply_head_m")?;
    config.validate()?;
    system.validate()?;
    let gga = config.effective_gga()?;
    let prep = PreparedSystem::<R>::new(client, system, &gga, config.dtype)?;

    let out = prep.solve_coupled_emitters(client, supply_head_m, config, &gga, None, None)?;
    let pass_tol_pa = pass_tolerance_pa(config);
    let head_results = prep.build_head_results(&out.p_pa, &out.q_m3_s, pass_tol_pa);
    let (margin_pa, limiting_head) = prep.min_margin_pa(&out.p_pa);
    let passed = head_results.iter().all(|h| h.meets_minimum);
    let total_sprinkler_flow_l_min: f64 = head_results.iter().map(|h| h.flow_l_min).sum();
    let total_demand_l_min = total_sprinkler_flow_l_min + prep.hose_l_min;
    let supply_pressure_bar = prep.gamma * (supply_head_m - prep.supply_elevation_m) / PA_PER_BAR;

    Ok(SupplyEvaluation {
        supply_head_m,
        supply_pressure_bar,
        passed,
        pressure_margin_bar: margin_pa / PA_PER_BAR,
        limiting_head,
        total_sprinkler_flow_l_min,
        total_demand_l_min,
        head_results,
        network_solution: out.net_sol,
        outer_iterations: out.emitter_iters,
    })
}

/// Convenience CPU wrapper around [`evaluate_supply_curve`] using [`CpuRuntime`].
pub fn evaluate_supply_curve_cpu(
    system: &SprinklerSystem,
    supply_head_m: f64,
    config: &FireSolverConfig,
) -> Result<SupplyEvaluation> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    evaluate_supply_curve::<CpuRuntime>(&client, system, supply_head_m, config)
}

fn finalize_solution<R: Runtime<DType = DType>>(
    prep: &PreparedSystem<R>,
    h_supply_m: f64,
    out: CoupledSolveOutput,
    outer_iterations: usize,
    config: &FireSolverConfig,
) -> SprinklerSolution
where
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    let pass_tol_pa = pass_tolerance_pa(config);
    let head_results = prep.build_head_results(&out.p_pa, &out.q_m3_s, pass_tol_pa);
    let (_, most_remote_head) = prep.min_margin_pa(&out.p_pa);
    let total_sprinkler_flow_l_min: f64 = head_results.iter().map(|h| h.flow_l_min).sum();
    let total_demand_l_min = total_sprinkler_flow_l_min + prep.hose_l_min;
    let required_supply_pressure_bar =
        prep.gamma * (h_supply_m - prep.supply_elevation_m) / PA_PER_BAR;

    SprinklerSolution {
        required_supply_head_m: h_supply_m,
        required_supply_pressure_bar,
        total_sprinkler_flow_l_min,
        total_demand_l_min,
        most_remote_head,
        head_results,
        network_solution: out.net_sol,
        outer_iterations,
    }
}

fn pass_tolerance_pa(config: &FireSolverConfig) -> f64 {
    match config.dtype {
        DType::F64 => 0.05 * config.pressure_tol_pa.max(1.0e-5),
        DType::F32 => 0.05 * config.pressure_tol_pa.max(1.0),
        _ => 1.0e-3,
    }
}

fn scaled_identity(n: usize, scale: f64) -> Vec<f64> {
    let mut mat = vec![0.0; n * n];
    for i in 0..n {
        mat[i * n + i] = scale;
    }
    mat
}

fn average_diag(mat: &[f64], n: usize) -> f64 {
    if n == 0 {
        return 1.0;
    }
    let sum: f64 = (0..n).map(|i| mat[i * n + i]).sum();
    sum / (n as f64)
}

fn set_scaled_identity(mat: &mut [f64], n: usize, scale: f64) {
    mat.fill(0.0);
    for i in 0..n {
        mat[i * n + i] = scale;
    }
}

fn update_good_broyden(
    h_inv: &mut [f64],
    m: usize,
    q_prev: &[f64],
    q_next: &[f64],
    f_prev: &[f64],
    f_next: &[f64],
) {
    let mut s = vec![0.0; m];
    let mut y = vec![0.0; m];
    let mut s_norm_sq = 0.0;
    for i in 0..m {
        s[i] = q_next[i] - q_prev[i];
        y[i] = f_next[i] - f_prev[i];
        s_norm_sq += s[i] * s[i];
    }
    if s_norm_sq == 0.0 {
        return;
    }

    let mut hy = vec![0.0; m];
    let mut s_h = vec![0.0; m];
    let mut hy_norm_sq = 0.0;
    let mut denom = 0.0;
    for i in 0..m {
        let mut row_hy = 0.0;
        let mut col_sh = 0.0;
        for j in 0..m {
            row_hy += h_inv[i * m + j] * y[j];
            col_sh += s[j] * h_inv[j * m + i];
        }
        hy[i] = row_hy;
        s_h[i] = col_sh;
        hy_norm_sq += row_hy * row_hy;
        denom += s[i] * row_hy;
    }

    let scale_guard = 1.0e-12 * s_norm_sq.sqrt() * hy_norm_sq.sqrt();
    if !denom.is_finite() || denom.abs() <= scale_guard {
        return;
    }

    let mut frob_sq = 0.0;
    for i in 0..m {
        let diff_i = s[i] - hy[i];
        for j in 0..m {
            let val = h_inv[i * m + j] + (diff_i * s_h[j]) / denom;
            if !val.is_finite() {
                set_scaled_identity(h_inv, m, 0.5);
                return;
            }
            h_inv[i * m + j] = val;
            frob_sq += val * val;
        }
    }

    if frob_sq.sqrt() > 100.0 * (m as f64).sqrt() {
        set_scaled_identity(h_inv, m, 0.5);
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
        other => Err(FireError::Fluid(FluidError::UnsupportedDType(other))),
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
        other => Err(FireError::Fluid(FluidError::UnsupportedDType(other))),
    }
}

#[cfg(test)]
mod tests {
    use mepr_fluid::{
        FrictionFormula, GRAVITY_M_S2, LinkId, NodeId, PipeNetwork, hazen_williams_headloss,
    };
    use numr::dtype::DType;

    use super::{
        FireSolverConfig, L_MIN_PER_M3_S, PA_PER_BAR, SprinklerHead, SprinklerSystem,
        evaluate_supply_curve_cpu, solve_sprinkler_system_cpu,
    };
    use crate::error::{FireError, Result};
    use crate::hazard::{HazardClassSpec, HazardPack};

    #[test]
    fn single_head_single_pipe_matches_exact_analytical_solution() -> Result<()> {
        let pack = HazardPack::builtin_reference()?;
        let lh = pack.require_class("light_hazard")?.clone();

        // Subtest A: pressure-governed (min_pressure_bar = 0.5 bar > (4.1 * 12 / 80)^2 = 0.3782 bar)
        let z_head = 6.0;
        let len = 45.0;
        let diam = 0.05;
        let c_hw = 120.0;
        let minor_k = 2.0;
        let k_metric = 80.0;
        let area_m2 = 12.0;

        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 0.0)?;
        net.add_junction(NodeId(2), z_head, 0.0)?;
        net.add_pipe(
            LinkId(1),
            NodeId(1),
            NodeId(2),
            len,
            diam,
            minor_k,
            FrictionFormula::HazenWilliams { c_factor: c_hw },
        )?;

        let head = SprinklerHead::new(NodeId(2), k_metric, area_m2, 0.5)?;
        let system = SprinklerSystem::new(net, NodeId(1), vec![head], lh.clone())?;
        let cfg = FireSolverConfig::default();
        let sol = solve_sprinkler_system_cpu(&system, &cfg)?;

        let p_min_bar = head.required_pressure_bar(&lh)?;
        assert!((p_min_bar - 0.5).abs() < 1.0e-12);
        let q_l_min_exact = k_metric * p_min_bar.sqrt();
        let q_m3_s_exact = q_l_min_exact / L_MIN_PER_M3_S;
        let (hf_exact, _) = hazen_williams_headloss(q_m3_s_exact, len, diam, c_hw, minor_k)?;
        let gamma = cfg.gga.fluid.density_kg_m3 * GRAVITY_M_S2;
        let h_supply_exact = z_head + (p_min_bar * PA_PER_BAR) / gamma + hf_exact;
        let p_supply_bar_exact = (gamma * h_supply_exact) / PA_PER_BAR;

        assert!((sol.required_supply_head_m - h_supply_exact).abs() < 1.0e-6);
        assert!((sol.required_supply_pressure_bar - p_supply_bar_exact).abs() < 1.0e-6);
        assert!((sol.total_sprinkler_flow_l_min - q_l_min_exact).abs() < 1.0e-6);
        assert!(
            (sol.total_demand_l_min - (q_l_min_exact + lh.hose_stream_allowance_l_min)).abs()
                < 1.0e-6
        );
        assert_eq!(sol.most_remote_head, NodeId(2));
        assert!(sol.head_results[0].meets_minimum);
        assert!((sol.head_results[0].flow_l_min - q_l_min_exact).abs() < 1.0e-6);

        // Subtest B: density-governed (OH2: (8.1 * 12 / 80)^2 = 1.476225 bar > 0.5 bar)
        let oh2 = pack.require_class("ordinary_hazard_2")?.clone();
        let sys_oh2 =
            SprinklerSystem::new(system.network.clone(), NodeId(1), vec![head], oh2.clone())?;
        let sol_oh2 = solve_sprinkler_system_cpu(&sys_oh2, &cfg)?;
        let p_req_oh2 = head.required_pressure_bar(&oh2)?;
        assert!((p_req_oh2 - (8.1 * 12.0 / 80.0_f64).powi(2)).abs() < 1.0e-12);
        let q_oh2_exact = k_metric * p_req_oh2.sqrt();
        let (hf_oh2, _) =
            hazen_williams_headloss(q_oh2_exact / L_MIN_PER_M3_S, len, diam, c_hw, minor_k)?;
        let h_oh2_exact = z_head + (p_req_oh2 * PA_PER_BAR) / gamma + hf_oh2;
        assert!((sol_oh2.required_supply_head_m - h_oh2_exact).abs() < 1.0e-6);
        assert!((sol_oh2.total_sprinkler_flow_l_min - q_oh2_exact).abs() < 1.0e-6);
        Ok(())
    }

    #[test]
    fn four_head_branch_line_tree_monotonic_pressures_and_exact_orifice_law() -> Result<()> {
        let pack = HazardPack::builtin_reference()?;
        let oh1 = pack.require_class("ordinary_hazard_1")?.clone();

        // Riser supply (Node 1) -> Branch junction 2 -> 3 -> 4 -> 5 (end head, most remote)
        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 0.0)?;
        net.add_junction(NodeId(2), 4.0, 0.0)?;
        net.add_junction(NodeId(3), 4.0, 0.0)?;
        net.add_junction(NodeId(4), 4.0, 0.0)?;
        net.add_junction(NodeId(5), 4.0, 0.0)?;

        let hw = FrictionFormula::HazenWilliams { c_factor: 120.0 };
        // Main feed pipe from riser to first branch head + 3 m spacing along branch
        net.add_pipe(LinkId(1), NodeId(1), NodeId(2), 25.0, 0.050, 1.5, hw)?;
        net.add_pipe(LinkId(2), NodeId(2), NodeId(3), 3.0, 0.040, 0.5, hw)?;
        net.add_pipe(LinkId(3), NodeId(3), NodeId(4), 3.0, 0.032, 0.5, hw)?;
        net.add_pipe(LinkId(4), NodeId(4), NodeId(5), 3.0, 0.025, 0.5, hw)?;

        let heads = vec![
            SprinklerHead::new(NodeId(2), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(3), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(4), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(5), 80.0, 12.0, 0.5)?,
        ];
        let p_req_bar = heads[3].required_pressure_bar(&oh1)?;

        let sys = SprinklerSystem::new(net, NodeId(1), heads.clone(), oh1.clone())?;
        let sol = solve_sprinkler_system_cpu(&sys, &FireSolverConfig::default())?;

        assert_eq!(sol.most_remote_head, NodeId(5));
        assert_eq!(sol.head_results.len(), 4);

        // Progressively higher pressures and flows from remote head 5 back to supply head 2
        for i in 0..3 {
            assert!(sol.head_results[i].pressure_bar > sol.head_results[i + 1].pressure_bar);
            assert!(sol.head_results[i].flow_l_min > sol.head_results[i + 1].flow_l_min);
        }

        // Most remote head operates at P_req and all heads obey Q = K * sqrt(P)
        assert!((sol.head_results[3].pressure_bar - p_req_bar).abs() < 1.0e-6);
        let mut flow_sum = 0.0;
        for (head, res) in heads.iter().zip(sol.head_results.iter()) {
            let expected_q = head.k_factor_metric * res.pressure_bar.sqrt();
            assert!((res.flow_l_min - expected_q).abs() < 1.0e-6);
            assert!(res.delivered_density_mm_min + 1.0e-6 >= oh1.design_density_mm_min);
            assert!(res.meets_minimum);
            flow_sum += res.flow_l_min;
        }
        assert!((sol.total_sprinkler_flow_l_min - flow_sum).abs() < 1.0e-9);
        assert!(
            (sol.total_demand_l_min - (flow_sum + oh1.hose_stream_allowance_l_min)).abs() < 1.0e-9
        );

        // Including in-network hose stream demand at junction 2 increases friction loss in Link 1
        // and raises required_supply_head_m while keeping remote head 5 at P_req.
        let sys_hose = sys.with_hose_allowance_node(NodeId(2))?;
        let sol_hose = solve_sprinkler_system_cpu(&sys_hose, &FireSolverConfig::default())?;
        assert!(sol_hose.required_supply_head_m > sol.required_supply_head_m);
        assert!((sol_hose.head_results[3].pressure_bar - p_req_bar).abs() < 1.0e-6);
        Ok(())
    }

    fn build_two_loop_grid_and_open_tree() -> Result<(SprinklerSystem, SprinklerSystem)> {
        let hazard = HazardClassSpec {
            id: "grid_test_oh2".to_string(),
            name: "Grid Test OH2".to_string(),
            design_density_mm_min: 8.1,
            remote_area_m2: 139.0,
            max_coverage_per_head_m2: 12.1,
            min_operating_pressure_bar: 0.5,
            hose_stream_allowance_l_min: 950.0,
            duration_min: 60.0,
        };
        let hw = FrictionFormula::HazenWilliams { c_factor: 120.0 };

        // 2-loop sprinkler grid:
        // Supply 1 -> Near cross-main 2 -> Far cross-main 3 -> 4 (loop 1: 2-3-4-5-2, loop 2: 4-5-6-7-4)
        // Branch lines carry active heads at nodes 4, 5, 6, 7, 8, 9.
        let mut grid = PipeNetwork::new();
        grid.add_reservoir(NodeId(1), 0.0)?;
        for id in 2..=9 {
            grid.add_junction(NodeId(id), 5.0, 0.0)?;
        }
        // Main riser + dual cross-mains (2-3-5-2 and 3-4-6-5)
        grid.add_pipe(LinkId(1), NodeId(1), NodeId(2), 30.0, 0.080, 1.5, hw)?;
        grid.add_pipe(LinkId(2), NodeId(2), NodeId(3), 10.0, 0.065, 0.5, hw)?;
        grid.add_pipe(LinkId(3), NodeId(2), NodeId(4), 10.0, 0.065, 0.5, hw)?;
        grid.add_pipe(LinkId(4), NodeId(3), NodeId(5), 6.0, 0.032, 0.2, hw)?;
        grid.add_pipe(LinkId(5), NodeId(4), NodeId(5), 6.0, 0.032, 0.2, hw)?;
        grid.add_pipe(LinkId(6), NodeId(3), NodeId(6), 4.0, 0.050, 0.3, hw)?;
        grid.add_pipe(LinkId(7), NodeId(4), NodeId(7), 4.0, 0.050, 0.3, hw)?;
        grid.add_pipe(LinkId(8), NodeId(6), NodeId(8), 6.0, 0.032, 0.2, hw)?;
        grid.add_pipe(LinkId(9), NodeId(7), NodeId(8), 6.0, 0.032, 0.2, hw)?;
        grid.add_pipe(LinkId(10), NodeId(5), NodeId(9), 4.0, 0.032, 0.2, hw)?;
        grid.add_pipe(LinkId(11), NodeId(8), NodeId(9), 4.0, 0.032, 0.2, hw)?;

        let heads = vec![
            SprinklerHead::new(NodeId(4), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(5), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(6), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(7), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(8), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(9), 80.0, 12.0, 0.5)?,
        ];

        // Equivalent open tree (disconnect loop return ties on links 5, 9, 11)
        let mut tree = PipeNetwork::new();
        tree.add_reservoir(NodeId(1), 0.0)?;
        for id in 2..=9 {
            tree.add_junction(NodeId(id), 5.0, 0.0)?;
        }
        tree.add_pipe(LinkId(1), NodeId(1), NodeId(2), 30.0, 0.080, 1.5, hw)?;
        tree.add_pipe(LinkId(2), NodeId(2), NodeId(3), 10.0, 0.065, 0.5, hw)?;
        tree.add_pipe(LinkId(3), NodeId(2), NodeId(4), 10.0, 0.065, 0.5, hw)?;
        tree.add_pipe(LinkId(4), NodeId(3), NodeId(5), 6.0, 0.032, 0.2, hw)?;
        tree.add_pipe(LinkId(6), NodeId(3), NodeId(6), 4.0, 0.050, 0.3, hw)?;
        tree.add_pipe(LinkId(7), NodeId(4), NodeId(7), 4.0, 0.050, 0.3, hw)?;
        tree.add_pipe(LinkId(8), NodeId(6), NodeId(8), 6.0, 0.032, 0.2, hw)?;
        tree.add_pipe(LinkId(10), NodeId(5), NodeId(9), 4.0, 0.032, 0.2, hw)?;

        let grid_sys = SprinklerSystem::new(grid, NodeId(1), heads.clone(), hazard.clone())?;
        let tree_sys = SprinklerSystem::new(tree, NodeId(1), heads, hazard)?;
        Ok((grid_sys, tree_sys))
    }

    #[test]
    fn looped_grid_requires_lower_head_than_open_tree_and_matches_f32_parity() -> Result<()> {
        let (grid_sys, tree_sys) = build_two_loop_grid_and_open_tree()?;

        let cfg_f64 = FireSolverConfig::default();
        let sol_grid_f64 = solve_sprinkler_system_cpu(&grid_sys, &cfg_f64)?;
        let sol_tree_f64 = solve_sprinkler_system_cpu(&tree_sys, &cfg_f64)?;

        assert!(sol_grid_f64.required_supply_head_m < sol_tree_f64.required_supply_head_m);
        assert!(
            sol_grid_f64.required_supply_pressure_bar < sol_tree_f64.required_supply_pressure_bar
        );
        assert!(sol_grid_f64.head_results.iter().all(|h| h.meets_minimum));
        assert!(sol_tree_f64.head_results.iter().all(|h| h.meets_minimum));

        // Verify F32 parity on numr::CpuRuntime
        let cfg_f32 = FireSolverConfig::for_dtype(DType::F32)?;
        let sol_grid_f32 = solve_sprinkler_system_cpu(&grid_sys, &cfg_f32)?;

        assert!(
            (sol_grid_f64.required_supply_head_m - sol_grid_f32.required_supply_head_m).abs()
                < 1.0e-2
        );
        assert!(
            (sol_grid_f64.total_sprinkler_flow_l_min - sol_grid_f32.total_sprinkler_flow_l_min)
                .abs()
                < 0.1
        );
        for (h64, h32) in sol_grid_f64
            .head_results
            .iter()
            .zip(sol_grid_f32.head_results.iter())
        {
            assert_eq!(h64.node_id, h32.node_id);
            assert!((h64.pressure_bar - h32.pressure_bar).abs() < 1.0e-3);
            assert!((h64.flow_l_min - h32.flow_l_min).abs() < 0.05);
            assert!(h32.meets_minimum);
        }
        Ok(())
    }

    #[test]
    fn hazard_pack_roundtrip_and_supply_curve_pass_fail_evaluation() -> Result<()> {
        let pack = HazardPack::builtin_reference()?;
        let json = pack.to_json_string()?;
        let decoded = HazardPack::from_json_str(&json)?;
        let hazard = decoded.require_class("ordinary_hazard_2")?.clone();

        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 0.0)?;
        net.add_junction(NodeId(2), 5.0, 0.0)?;
        net.add_junction(NodeId(3), 5.0, 0.0)?;
        let hw = FrictionFormula::HazenWilliams { c_factor: 120.0 };
        net.add_pipe(LinkId(1), NodeId(1), NodeId(2), 20.0, 0.065, 1.0, hw)?;
        net.add_pipe(LinkId(2), NodeId(2), NodeId(3), 6.0, 0.032, 0.5, hw)?;

        let heads = vec![
            SprinklerHead::new(NodeId(2), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(3), 80.0, 12.0, 0.5)?,
        ];
        let sys = SprinklerSystem::new(net, NodeId(1), heads, hazard)?;
        let cfg = FireSolverConfig::default();
        let req = solve_sprinkler_system_cpu(&sys, &cfg)?;

        // Surplus supply head passes with positive pressure margin
        let eval_pass = evaluate_supply_curve_cpu(&sys, req.required_supply_head_m + 2.5, &cfg)?;
        assert!(eval_pass.passed);
        assert!(eval_pass.pressure_margin_bar > 0.15);
        eval_pass.ensure_passed()?;

        // Exact required supply head passes with ~zero margin
        let eval_exact = evaluate_supply_curve_cpu(&sys, req.required_supply_head_m, &cfg)?;
        assert!(eval_exact.passed);
        assert!(eval_exact.pressure_margin_bar >= -1.0e-6);
        assert!(eval_exact.pressure_margin_bar < 1.0e-5);

        // Deficient supply head fails with negative margin and InsufficientPressure via ensure_passed
        let eval_fail = evaluate_supply_curve_cpu(&sys, req.required_supply_head_m - 1.5, &cfg)?;
        assert!(!eval_fail.passed);
        assert!(eval_fail.pressure_margin_bar < -0.1);
        assert_eq!(eval_fail.limiting_head, NodeId(3));
        assert!(matches!(
            eval_fail.ensure_passed(),
            Err(FireError::InsufficientPressure(_))
        ));

        // Sub-elevation dry supply head clamps orifice flow cleanly to 0 without NaN
        let eval_dry = evaluate_supply_curve_cpu(&sys, 2.0, &cfg)?;
        assert!(!eval_dry.passed);
        assert!(eval_dry.pressure_margin_bar < -1.0);
        for h in &eval_dry.head_results {
            assert!((h.flow_l_min - 0.0).abs() < 1.0e-12);
            assert!(h.pressure_bar < 0.0);
            assert!(!h.meets_minimum);
        }
        Ok(())
    }

    #[test]
    fn validation_and_error_paths_report_typed_fire_errors() -> Result<()> {
        let pack = HazardPack::builtin_reference()?;
        let lh = pack.require_class("light_hazard")?.clone();

        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 20.0)?;
        net.add_junction(NodeId(2), 4.0, 0.0)?;
        net.add_pipe(
            LinkId(1),
            NodeId(1),
            NodeId(2),
            15.0,
            0.05,
            0.0,
            FrictionFormula::HazenWilliams { c_factor: 120.0 },
        )?;

        assert!(matches!(
            SprinklerHead::new(NodeId(2), 0.0, 12.0, 0.5),
            Err(FireError::InvalidInput(_))
        ));

        assert!(matches!(
            SprinklerSystem::new(net.clone(), NodeId(1), vec![], lh.clone()),
            Err(FireError::InvalidInput(_))
        ));

        let head = SprinklerHead::new(NodeId(2), 80.0, 12.0, 0.5)?;
        assert!(matches!(
            SprinklerSystem::new(net.clone(), NodeId(99), vec![head], lh.clone()),
            Err(FireError::InvalidInput(_))
        ));

        // Closed valve isolates sprinkler head so required pressure is unreachable
        let mut blocked = PipeNetwork::new();
        blocked.add_reservoir(NodeId(1), 20.0)?;
        blocked.add_junction(NodeId(2), 4.0, 0.0)?;
        blocked.add_valve(LinkId(1), NodeId(1), NodeId(2), 0.05, 1.0, 0.0)?;
        let blocked_sys = SprinklerSystem::new(blocked, NodeId(1), vec![head], lh)?;
        assert!(matches!(
            solve_sprinkler_system_cpu(&blocked_sys, &FireSolverConfig::default()),
            Err(FireError::InsufficientPressure(_))
        ));

        assert!(matches!(
            FireSolverConfig::for_dtype(DType::F16),
            Err(FireError::Fluid(_))
        ));
        Ok(())
    }

    #[test]
    fn mixed_elevation_partial_dry_heads_and_pump_discharge_elevation() -> Result<()> {
        let pack = HazardPack::builtin_reference()?;
        let lh = pack.require_class("light_hazard")?.clone();
        let hw = FrictionFormula::HazenWilliams { c_factor: 120.0 };

        // Suction reservoir 1 -> pump discharge junction 2 (supply_node at z=2.0 m)
        // -> shared riser tee 10 -> low head 3 (z=3.0 m) and high head 4 (z=10.0 m).
        let mut net = PipeNetwork::new();
        net.add_reservoir(NodeId(1), 0.0)?;
        net.add_junction(NodeId(2), 2.0, 0.0)?;
        net.add_junction(NodeId(10), 2.5, 0.0)?;
        net.add_junction(NodeId(3), 3.0, 0.0)?;
        net.add_junction(NodeId(4), 10.0, 0.0)?;
        net.add_pipe(LinkId(1), NodeId(1), NodeId(2), 5.0, 0.1, 0.0, hw)?;
        net.add_pipe(LinkId(2), NodeId(2), NodeId(10), 20.0, 0.032, 0.5, hw)?;
        net.add_pipe(LinkId(3), NodeId(10), NodeId(3), 5.0, 0.05, 0.5, hw)?;
        net.add_pipe(LinkId(4), NodeId(10), NodeId(4), 5.0, 0.05, 0.5, hw)?;

        let heads = vec![
            SprinklerHead::new(NodeId(3), 80.0, 12.0, 0.5)?,
            SprinklerHead::new(NodeId(4), 80.0, 12.0, 0.5)?,
        ];
        let sys = SprinklerSystem::new(net, NodeId(2), heads, lh)?;
        let cfg = FireSolverConfig::default();

        // Supply head at z=10.5 m: head 3 flow creates shared-pipe friction dropping head 4 dry.
        let eval_partial = evaluate_supply_curve_cpu(&sys, 10.5, &cfg)?;
        assert!(!eval_partial.passed);
        assert!(eval_partial.head_results[0].flow_l_min > 40.0);
        assert!(eval_partial.head_results[1].pressure_bar <= 0.0);
        assert!((eval_partial.head_results[1].flow_l_min - 0.0).abs() < 1.0e-9);

        // Solving with supply_node = Junction(2) at elevation 2.0 m reports gauge pressure at 2.0 m.
        let sol = solve_sprinkler_system_cpu(&sys, &cfg)?;
        let gamma = cfg.gga.fluid.density_kg_m3 * GRAVITY_M_S2;
        let expected_p_supply = gamma * (sol.required_supply_head_m - 2.0) / PA_PER_BAR;
        assert!((sol.required_supply_pressure_bar - expected_p_supply).abs() < 1.0e-9);
        assert_eq!(sol.most_remote_head, NodeId(4));
        assert!(sol.head_results.iter().all(|h| h.meets_minimum));
        Ok(())
    }
}
