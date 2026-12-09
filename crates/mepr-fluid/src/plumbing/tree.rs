//! Bottom-up demand accumulation, bore selection, and GGA pressure verification for plumbing
//! trees.

use std::collections::{BTreeMap, VecDeque};

use numr::algorithm::linalg::LinearAlgebraAlgorithms;
use numr::dtype::DType;
use numr::ops::{ScalarOps, TensorOps};
use numr::runtime::Runtime;
use numr::runtime::cpu::{CpuDevice, CpuRuntime};

use super::bore::{BoreSelection, bore_diameter_m, select_nominal_bore_dn};
use super::demand::fixture_units_to_flow_m3_s;
use super::types::{
    PlumbingSizingConfig, PlumbingTreeNode, PlumbingTreeReport, PlumbingViolation,
    SizedPlumbingSegment,
};
use crate::error::{FluidError, Result, check_finite, check_non_negative, check_positive};
use crate::network::{FrictionFormula, LinkId, LinkKind, NodeId, NodeKind, PipeNetwork};
use crate::solver::{GgaConfig, solve_pipe_network};

/// Validated tree topology with bottom-up accumulated fixture units.
struct Topology {
    root_idx: usize,
    parent_indices: Vec<Option<usize>>,
    cumulative_fu: Vec<f64>,
}

fn invalid(msg: String) -> FluidError {
    FluidError::InvalidParameter(msg)
}

fn validate_nodes(nodes: &[PlumbingTreeNode]) -> Result<(BTreeMap<&str, usize>, usize)> {
    let mut id_to_idx: BTreeMap<&str, usize> = BTreeMap::new();
    let mut root_idx: Option<usize> = None;
    for (idx, n) in nodes.iter().enumerate() {
        if n.id.trim().is_empty() {
            return Err(invalid(
                "plumbing tree node id must not be empty".to_string(),
            ));
        }
        if id_to_idx.insert(n.id.as_str(), idx).is_some() {
            return Err(invalid(format!(
                "duplicate plumbing tree node id '{}'",
                n.id
            )));
        }
        check_finite(n.elevation_m, &format!("node '{}' elevation_m", n.id))?;
        check_non_negative(n.fixture_units, &format!("node '{}' fixture_units", n.id))?;
        check_non_negative(n.minor_loss_k, &format!("node '{}' minor_loss_k", n.id))?;
        if let Some(p) = n.min_pressure_pa {
            check_finite(p, &format!("node '{}' min_pressure_pa", n.id))?;
        }
        if n.parent_id.is_none() {
            if root_idx.is_some() {
                return Err(invalid(
                    "plumbing tree must have exactly one root node (parent_id = None)".to_string(),
                ));
            }
            if n.fixture_units != 0.0 {
                return Err(invalid(format!(
                    "root node '{}' is the supply and cannot carry fixture units",
                    n.id
                )));
            }
            root_idx = Some(idx);
        } else {
            check_positive(n.pipe_length_m, &format!("node '{}' pipe_length_m", n.id))?;
        }
    }
    let root_idx = root_idx.ok_or_else(|| {
        invalid("plumbing tree requires a supply root node with parent_id = None".to_string())
    })?;
    Ok((id_to_idx, root_idx))
}

fn build_topology(nodes: &[PlumbingTreeNode]) -> Result<Topology> {
    let (id_to_idx, root_idx) = validate_nodes(nodes)?;
    let mut parent_indices: Vec<Option<usize>> = vec![None; nodes.len()];
    let mut remaining_children: Vec<usize> = vec![0; nodes.len()];
    for (idx, n) in nodes.iter().enumerate() {
        if let Some(pid) = &n.parent_id {
            let &pidx = id_to_idx.get(pid.as_str()).ok_or_else(|| {
                invalid(format!(
                    "plumbing node '{}' references unknown parent_id '{pid}'",
                    n.id
                ))
            })?;
            parent_indices[idx] = Some(pidx);
            remaining_children[pidx] += 1;
        }
    }

    // Kahn's algorithm from the leaves up; also detects cycles and disconnected branches.
    let mut cumulative_fu: Vec<f64> = nodes.iter().map(|n| n.fixture_units).collect();
    let mut queue: VecDeque<usize> = remaining_children
        .iter()
        .enumerate()
        .filter(|&(_, &cnt)| cnt == 0)
        .map(|(idx, _)| idx)
        .collect();
    let mut visited = 0_usize;
    while let Some(idx) = queue.pop_front() {
        visited += 1;
        if let Some(pidx) = parent_indices[idx] {
            cumulative_fu[pidx] += cumulative_fu[idx];
            remaining_children[pidx] -= 1;
            if remaining_children[pidx] == 0 {
                queue.push_back(pidx);
            }
        }
    }
    if visited != nodes.len() {
        return Err(invalid(
            "plumbing tree contains a cycle or disconnected branch".to_string(),
        ));
    }
    Ok(Topology {
        root_idx,
        parent_indices,
        cumulative_fu,
    })
}

struct BuiltNetwork {
    network: PipeNetwork,
    node_ids: Vec<NodeId>,
    link_ids: Vec<Option<LinkId>>,
}

fn build_network(
    nodes: &[PlumbingTreeNode],
    topo: &Topology,
    bores: &[BoreSelection],
    config: &PlumbingSizingConfig,
    total_fixture_units: f64,
    total_design_flow_m3_s: f64,
) -> Result<BuiltNetwork> {
    let mut network = PipeNetwork::new();
    let mut node_ids: Vec<NodeId> = Vec::with_capacity(nodes.len());
    for (idx, n) in nodes.iter().enumerate() {
        let id = NodeId(
            u32::try_from(idx + 1)
                .map_err(|_| invalid("plumbing tree node count exceeds u32".to_string()))?,
        );
        let kind = if idx == topo.root_idx {
            NodeKind::Reservoir {
                total_head_m: config.supply_head_m,
            }
        } else {
            let base_demand_m3_s = if total_fixture_units > 0.0 && n.fixture_units > 0.0 {
                total_design_flow_m3_s * (n.fixture_units / total_fixture_units)
            } else {
                0.0
            };
            NodeKind::Junction {
                elevation_m: n.elevation_m,
                base_demand_m3_s,
            }
        };
        network.add_node(id, kind)?;
        node_ids.push(id);
    }

    let mut link_ids: Vec<Option<LinkId>> = vec![None; nodes.len()];
    let mut next_lid = 1_u32;
    for (idx, n) in nodes.iter().enumerate() {
        let Some(pidx) = topo.parent_indices[idx] else {
            continue;
        };
        let lid = LinkId(next_lid);
        next_lid = next_lid.saturating_add(1);
        network.add_link(
            lid,
            node_ids[pidx],
            node_ids[idx],
            LinkKind::Pipe {
                length_m: n.pipe_length_m,
                diameter_m: bore_diameter_m(bores[idx].nominal_dn_mm),
                minor_loss_k: n.minor_loss_k,
                formula: FrictionFormula::DarcyWeisbach {
                    roughness_m: config.roughness_m,
                },
            },
        )?;
        link_ids[idx] = Some(lid);
    }
    Ok(BuiltNetwork {
        network,
        node_ids,
        link_ids,
    })
}

/// Sizes a domestic water pipe tree and verifies pressures with the Global Gradient Algorithm.
///
/// Fixture units accumulate bottom-up (Kahn), each segment's design flow comes from
/// `config.curve`, and the smallest nominal bore (`DN15` to `DN150`) meeting the velocity and
/// Darcy-Weisbach gradient limits is selected. The root becomes a fixed-head reservoir at
/// `config.supply_head_m`, node demand is the root design flow split by each node's own fixture
/// units, and [`solve_pipe_network`] returns pressures, velocities, and headlosses. Limit
/// violations are reported in the result, not as errors.
///
/// Returns an error for empty or malformed trees (duplicate ids, unknown parents, cycles, several
/// roots), invalid configuration, negative or non-finite inputs, or solver failure.
pub fn size_plumbing_tree<R>(
    client: &R::Client,
    nodes: &[PlumbingTreeNode],
    config: &PlumbingSizingConfig,
) -> Result<PlumbingTreeReport>
where
    R: Runtime<DType = DType>,
    R::Client: TensorOps<R> + ScalarOps<R> + LinearAlgebraAlgorithms<R>,
{
    config.validate()?;
    if !R::computes_float_dtype(config.dtype) {
        return Err(FluidError::UnsupportedDType(config.dtype));
    }
    if nodes.is_empty() {
        return Err(invalid(
            "plumbing tree must contain at least one node".to_string(),
        ));
    }
    let topo = build_topology(nodes)?;
    let total_fixture_units = topo.cumulative_fu[topo.root_idx];
    let total_design_flow_m3_s = fixture_units_to_flow_m3_s(&config.curve, total_fixture_units)?;

    let mut violations: Vec<PlumbingViolation> = Vec::new();
    let mut bores: Vec<BoreSelection> = Vec::with_capacity(nodes.len());
    let mut design_flows: Vec<f64> = vec![0.0; nodes.len()];
    for (idx, n) in nodes.iter().enumerate() {
        if topo.parent_indices[idx].is_none() {
            bores.push(select_nominal_bore_dn(0.0, config)?);
            continue;
        }
        let q = fixture_units_to_flow_m3_s(&config.curve, topo.cumulative_fu[idx])?;
        design_flows[idx] = q;
        let sel = select_nominal_bore_dn(q, config)?;
        if !sel.within_limits {
            violations.push(PlumbingViolation::Oversize {
                node_id: n.id.clone(),
                design_flow_m3_s: q,
                nominal_dn_mm: sel.nominal_dn_mm,
            });
        }
        bores.push(sel);
    }

    let built = build_network(
        nodes,
        &topo,
        &bores,
        config,
        total_fixture_units,
        total_design_flow_m3_s,
    )?;
    let mut gga_cfg = GgaConfig::for_dtype(config.dtype)?;
    gga_cfg.fluid = config.fluid.clone();
    let sol = solve_pipe_network::<R>(client, &built.network, &gga_cfg)?;

    let mut node_pressures_pa: BTreeMap<String, f64> = BTreeMap::new();
    let mut min_pressure_pa = f64::INFINITY;
    for (idx, n) in nodes.iter().enumerate() {
        let p_pa = sol.node_pressure_pa(built.node_ids[idx])?;
        node_pressures_pa.insert(n.id.clone(), p_pa);
        if idx == topo.root_idx {
            continue;
        }
        min_pressure_pa = min_pressure_pa.min(p_pa);
        let required_pa = n.min_pressure_pa.unwrap_or(config.default_min_pressure_pa);
        if p_pa < required_pa {
            violations.push(PlumbingViolation::LowPressure {
                node_id: n.id.clone(),
                pressure_pa: p_pa,
                required_pa,
            });
        }
    }

    let mut segments = Vec::with_capacity(nodes.len().saturating_sub(1));
    let mut max_velocity_m_s = 0.0_f64;
    for (idx, n) in nodes.iter().enumerate() {
        let (Some(pidx), Some(lid)) = (topo.parent_indices[idx], built.link_ids[idx]) else {
            continue;
        };
        let velocity_m_s = sol.link_velocity_m_s(lid)?.abs();
        max_velocity_m_s = max_velocity_m_s.max(velocity_m_s);
        if velocity_m_s > config.max_velocity_m_s + 1.0e-9 {
            violations.push(PlumbingViolation::HighVelocity {
                node_id: n.id.clone(),
                velocity_m_s,
                max_velocity_m_s: config.max_velocity_m_s,
            });
        }
        let dn = bores[idx].nominal_dn_mm;
        segments.push(SizedPlumbingSegment {
            node_id: n.id.clone(),
            parent_id: nodes[pidx].id.clone(),
            cumulative_fixture_units: topo.cumulative_fu[idx],
            design_flow_m3_s: design_flows[idx],
            nominal_dn_mm: dn,
            internal_diameter_m: bore_diameter_m(dn),
            velocity_m_s,
            friction_gradient_pa_per_m: bores[idx].gradient_pa_per_m,
            headloss_m: sol.link_headloss_m(lid)?,
        });
    }

    Ok(PlumbingTreeReport {
        total_fixture_units,
        total_design_flow_m3_s,
        segments,
        node_pressures_pa,
        min_pressure_pa: if min_pressure_pa.is_finite() {
            min_pressure_pa
        } else {
            0.0
        },
        max_velocity_m_s,
        max_residual: sol.max_residual,
        passed: violations.is_empty(),
        violations,
    })
}

/// Runs [`size_plumbing_tree`] on the default CPU runtime client.
pub fn size_plumbing_tree_cpu(
    nodes: &[PlumbingTreeNode],
    config: &PlumbingSizingConfig,
) -> Result<PlumbingTreeReport> {
    let device = CpuDevice::new();
    let client = CpuRuntime::default_client(&device);
    size_plumbing_tree::<CpuRuntime>(&client, nodes, config)
}

#[cfg(test)]
mod tests {
    use super::size_plumbing_tree_cpu;
    use crate::error::Result;
    use crate::plumbing::{
        FixtureDemandCurve, GPM_TO_M3_S, PlumbingSizingConfig, PlumbingTreeNode, PlumbingViolation,
    };

    fn node(id: &str, parent: Option<&str>, units: f64, len: f64) -> PlumbingTreeNode {
        PlumbingTreeNode {
            id: id.to_string(),
            parent_id: parent.map(str::to_string),
            elevation_m: 0.0,
            pipe_length_m: len,
            minor_loss_k: 0.0,
            fixture_units: units,
            min_pressure_pa: None,
        }
    }

    /// Root -> A (10 WSFU), root -> B (6 WSFU) -> C (4 WSFU): total 20 WSFU.
    fn tree() -> Vec<PlumbingTreeNode> {
        vec![
            node("root", None, 0.0, 0.0),
            node("a", Some("root"), 10.0, 20.0),
            node("b", Some("root"), 6.0, 15.0),
            node("c", Some("b"), 4.0, 10.0),
        ]
    }

    #[test]
    fn root_demand_is_sum_of_leaves_and_gga_converges() -> Result<()> {
        let cfg = PlumbingSizingConfig::default();
        let report = size_plumbing_tree_cpu(&tree(), &cfg)?;
        assert!((report.total_fixture_units - 20.0).abs() < 1.0e-12);
        // Flush tank, 20 WSFU = 19.6 GPM.
        assert!((report.total_design_flow_m3_s - 19.6 * GPM_TO_M3_S).abs() < 1.0e-12);
        let seg = |id: &str| report.segments.iter().find(|s| s.node_id == id);
        let a = seg("a").map(|s| s.cumulative_fixture_units);
        let b = seg("b").map(|s| s.cumulative_fixture_units);
        assert_eq!((a, b), (Some(10.0), Some(10.0)));
        assert_eq!(seg("c").map(|s| s.cumulative_fixture_units), Some(4.0));
        // Trunk segments to a and b carry equal units, so equal design flow.
        let qa = seg("a").map(|s| s.design_flow_m3_s).unwrap_or(f64::NAN);
        assert!((qa - 14.6 * GPM_TO_M3_S).abs() < 1.0e-12);
        assert!(
            report.max_residual < 1.0e-6,
            "residual {}",
            report.max_residual
        );
        // 35 m head is 343 kPa; losses over tens of metres of DN25..DN40 stay well below that.
        assert!(report.min_pressure_pa > 100_000.0);
        assert!(report.passed, "{:?}", report.violations);
        Ok(())
    }

    #[test]
    fn root_with_fixture_units_is_rejected() {
        let config = PlumbingSizingConfig::default();
        let nodes = vec![
            node("root", None, 2.0, 0.0),
            node("a", Some("root"), 10.0, 20.0),
        ];
        assert!(size_plumbing_tree_cpu(&nodes, &config).is_err());
    }

    #[test]
    fn lowering_root_head_triggers_low_pressure() -> Result<()> {
        let cfg = PlumbingSizingConfig {
            supply_head_m: 5.0,
            ..PlumbingSizingConfig::default()
        };
        // 5 m of head is at most about 49 kPa, below the 100 kPa default.
        let report = size_plumbing_tree_cpu(&tree(), &cfg)?;
        assert!(!report.passed);
        assert!(report.violations.iter().any(|v| matches!(
            v,
            PlumbingViolation::LowPressure { required_pa, pressure_pa, .. }
                if *required_pa == 100_000.0 && *pressure_pa < 100_000.0
        )));
        Ok(())
    }

    #[test]
    fn oversized_demand_reports_oversize() -> Result<()> {
        let nodes = vec![
            node("root", None, 0.0, 0.0),
            node("a", Some("root"), 20_000.0, 10.0),
        ];
        let cfg = PlumbingSizingConfig {
            curve: FixtureDemandCurve::IpcFlushValve,
            ..PlumbingSizingConfig::default()
        };
        let report = size_plumbing_tree_cpu(&nodes, &cfg)?;
        assert!(report.violations.iter().any(|v| matches!(
            v,
            PlumbingViolation::Oversize {
                nominal_dn_mm: 150,
                ..
            }
        )));
        Ok(())
    }

    #[test]
    fn rejects_malformed_trees_and_bad_input() {
        let cfg = PlumbingSizingConfig::default();
        assert!(size_plumbing_tree_cpu(&[], &cfg).is_err());
        let mut neg = tree();
        neg[1].fixture_units = -1.0;
        assert!(size_plumbing_tree_cpu(&neg, &cfg).is_err());
        let mut nan = tree();
        nan[1].fixture_units = f64::NAN;
        assert!(size_plumbing_tree_cpu(&nan, &cfg).is_err());
        let mut orphan = tree();
        orphan[3].parent_id = Some("missing".to_string());
        assert!(size_plumbing_tree_cpu(&orphan, &cfg).is_err());
        let mut cycle = tree();
        cycle[1].parent_id = Some("c".to_string());
        cycle[2].parent_id = Some("a".to_string());
        assert!(size_plumbing_tree_cpu(&cycle, &cfg).is_err());
    }
}
