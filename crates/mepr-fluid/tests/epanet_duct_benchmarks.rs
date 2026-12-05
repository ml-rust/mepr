//! Worked analytical benchmarks for EPANET 2.2 pipe networks and ASHRAE Fundamentals Ch. 21
//! HVAC duct sizing (`mepr-fluid`).

use std::f64::consts::PI;

use mepr_core::FluidSpec;
use mepr_fluid::{
    DEFAULT_STATIC_REGAIN_FACTOR, DuctSectionId, DuctShape, DuctSizingMethod, DuctTreeConfig,
    DuctTreeSection, FrictionFormula, GALVANIZED_STEEL_ROUGHNESS_M, GgaConfig, LinkId, NodeId,
    NodeKind, PipeNetwork, STANDARD_DUCT_INCREMENT_25MM_M, STANDARD_DUCT_INCREMENT_50MM_M,
    StaticRegainSection, darcy_weisbach_friction, duct_pressure_loss, hazen_williams_headloss,
    size_duct_equal_friction, size_duct_run_static_regain, size_duct_static_regain, size_duct_tree,
    size_rectangular_duct_equal_friction, solve_pipe_network_cpu,
};

fn hw_flow_from_headloss(dh_m: f64, length_m: f64, diameter_m: f64, c_factor: f64) -> f64 {
    let k_hw = 10.67 * length_m / (c_factor.powf(1.852) * diameter_m.powf(4.8704));
    dh_m.signum() * (dh_m.abs() / k_hw).powf(1.0 / 1.852)
}

#[test]
fn epanet_three_reservoir_problem_matches_exact_analytical_reference()
-> Result<(), Box<dyn std::error::Error>> {
    // Classic 3-reservoir benchmark:
    //   R1 (H = 100 m) --P1(L=1000, D=0.30, C=130)--> J4 (z=20 m, d=0)
    //   R2 (H =  80 m) --P2(L= 800, D=0.25, C=130)--> J4
    //   J4             --P3(L=1200, D=0.20, C=130)--> R3 (H = 60 m)
    let h1 = 100.0;
    let h2 = 80.0;
    let h3 = 60.0;
    let c = 130.0;

    let mut net = PipeNetwork::new();
    net.add_reservoir(NodeId(1), h1)?;
    net.add_reservoir(NodeId(2), h2)?;
    net.add_reservoir(NodeId(3), h3)?;
    net.add_junction(NodeId(4), 20.0, 0.0)?;

    let hw = FrictionFormula::HazenWilliams { c_factor: c };
    net.add_pipe(LinkId(1), NodeId(1), NodeId(4), 1000.0, 0.30, 0.0, hw)?;
    net.add_pipe(LinkId(2), NodeId(2), NodeId(4), 800.0, 0.25, 0.0, hw)?;
    net.add_pipe(LinkId(3), NodeId(4), NodeId(3), 1200.0, 0.20, 0.0, hw)?;

    let cfg = GgaConfig {
        head_tolerance_m: 1.0e-10,
        flow_tolerance_m3_s: 1.0e-12,
        ..GgaConfig::default()
    };
    let sol = solve_pipe_network_cpu(&net, &cfg)?;

    // Exact 1D analytical reference by bisecting Q1(H4) + Q2(H4) - Q3(H4) = 0.
    let net_inflow = |h4: f64| -> f64 {
        hw_flow_from_headloss(h1 - h4, 1000.0, 0.30, c)
            + hw_flow_from_headloss(h2 - h4, 800.0, 0.25, c)
            - hw_flow_from_headloss(h4 - h3, 1200.0, 0.20, c)
    };
    let mut lo = h3;
    let mut hi = h1;
    for _ in 0..100 {
        let mid = 0.5 * (lo + hi);
        if net_inflow(mid) > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let h4_ref = 0.5 * (lo + hi);
    let q1_ref = hw_flow_from_headloss(h1 - h4_ref, 1000.0, 0.30, c);
    let q2_ref = hw_flow_from_headloss(h2 - h4_ref, 800.0, 0.25, c);
    let q3_ref = hw_flow_from_headloss(h4_ref - h3, 1200.0, 0.20, c);

    let h4 = sol.node_head_m(NodeId(4))?;
    let q1 = sol.link_flow_m3_s(LinkId(1))?;
    let q2 = sol.link_flow_m3_s(LinkId(2))?;
    let q3 = sol.link_flow_m3_s(LinkId(3))?;

    assert!(
        (h4 - h4_ref).abs() < 1.0e-8,
        "H4 mismatch: {h4} vs {h4_ref}"
    );
    assert!(
        (q1 - q1_ref).abs() < 1.0e-9,
        "Q1 mismatch: {q1} vs {q1_ref}"
    );
    assert!(
        (q2 - q2_ref).abs() < 1.0e-9,
        "Q2 mismatch: {q2} vs {q2_ref}"
    );
    assert!(
        (q3 - q3_ref).abs() < 1.0e-9,
        "Q3 mismatch: {q3} vs {q3_ref}"
    );
    assert!(
        (q1 + q2 - q3).abs() < 1.0e-9,
        "J4 continuity error: {}",
        q1 + q2 - q3
    );

    // Verify independent headloss closure along each branch.
    let (hf1, _) = hazen_williams_headloss(q1, 1000.0, 0.30, c, 0.0)?;
    let (hf2, _) = hazen_williams_headloss(q2, 800.0, 0.25, c, 0.0)?;
    let (hf3, _) = hazen_williams_headloss(q3, 1200.0, 0.20, c, 0.0)?;
    assert!(((h1 - h4) - hf1).abs() < 1.0e-8);
    assert!(((h2 - h4) - hf2).abs() < 1.0e-8);
    assert!(((h4 - h3) - hf3).abs() < 1.0e-8);
    Ok(())
}

#[test]
fn epanet_looped_network_satisfies_nodal_continuity_and_loop_headloss_closure()
-> Result<(), Box<dyn std::error::Error>> {
    // Classic 2-loop Alperovits-Shamir (1977) network solved to tight EPANET 2.2 tolerances.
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

    let cfg = GgaConfig {
        head_tolerance_m: 1.0e-10,
        flow_tolerance_m3_s: 1.0e-12,
        ..GgaConfig::default()
    };
    let sol = solve_pipe_network_cpu(&net, &cfg)?;

    // Nodal continuity: sum(Q_in) - sum(Q_out) - demand == 0 to < 1e-9 m^3/s.
    let mut total_demand = 0.0;
    for node in net.nodes() {
        if let NodeKind::Junction {
            base_demand_m3_s, ..
        } = node.kind
        {
            total_demand += base_demand_m3_s;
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
                (net_inflow - base_demand_m3_s).abs() < 1.0e-9,
                "node {} continuity residual {}",
                node.id,
                (net_inflow - base_demand_m3_s).abs()
            );
        }
    }
    // Reservoir inflow equals total system demand.
    assert!((sol.link_flow_m3_s(LinkId(1))? - total_demand).abs() < 1.0e-9);

    // Loop 1 closure: 2 -> 3 -> 5 -> 4 -> 2 (+P2 + P7 - P4 - P3 == 0) to < 1e-8 m.
    let loop1_hf = sol.link_headloss_m(LinkId(2))? + sol.link_headloss_m(LinkId(7))?
        - sol.link_headloss_m(LinkId(4))?
        - sol.link_headloss_m(LinkId(3))?;
    assert!(loop1_hf.abs() < 1.0e-8, "loop 1 closure error: {loop1_hf}");

    // Loop 2 closure: 4 -> 5 -> 7 -> 6 -> 4 (+P4 - P8 - P6 - P5 == 0) to < 1e-8 m.
    let loop2_hf = sol.link_headloss_m(LinkId(4))?
        - sol.link_headloss_m(LinkId(8))?
        - sol.link_headloss_m(LinkId(6))?
        - sol.link_headloss_m(LinkId(5))?;
    assert!(loop2_hf.abs() < 1.0e-8, "loop 2 closure error: {loop2_hf}");

    // Per-link energy consistency: H_from - H_to == h_f(Q) to < 1e-8 m.
    for link in net.links() {
        let dh = sol.node_head_m(link.from)? - sol.node_head_m(link.to)?;
        let hf = sol.link_headloss_m(link.id)?;
        assert!(
            (dh - hf).abs() < 1.0e-8,
            "link {} energy residual {}",
            link.id,
            (dh - hf).abs()
        );
    }
    Ok(())
}

#[test]
fn ashrae_huebscher_equal_friction_and_static_regain_parity()
-> Result<(), Box<dyn std::error::Error>> {
    // 1. Huebscher equivalent circular diameter: 400 x 200 mm -> 304.67 mm.
    let rect = DuctShape::Rectangular {
        width_m: 0.400,
        height_m: 0.200,
    };
    let d_e = rect.equivalent_diameter_m()?;
    let d_e_exact = 1.30 * (0.400_f64 * 0.200).powf(0.625) / (0.400_f64 + 0.200).powf(0.25);
    assert!((d_e - d_e_exact).abs() < 1.0e-12);
    assert!(
        (d_e * 1000.0 - 304.67).abs() < 0.01,
        "400x200 mm Huebscher D_e expected 304.67 mm, got {:.2} mm",
        d_e * 1000.0
    );

    // 2. Equal-friction pressure drop matches ASHRAE Fundamentals Ch. 21 friction chart (< 1%).
    // Reference point: standard air 20 C, galvanized steel (eps = 0.09 mm), D = 400 mm, Q = 1.0 m^3/s.
    let air = FluidSpec::air_20c();
    let d = 0.400;
    let q = 1.0;
    let loss = duct_pressure_loss(
        DuctShape::Circular { diameter_m: d },
        1.0,
        q,
        GALVANIZED_STEEL_ROUGHNESS_M,
        &[],
        &air,
    )?;
    let v_ref = q / (PI * 0.25 * d * d);
    let re_ref = air.density_kg_m3 * v_ref * d / air.dynamic_viscosity_pa_s;
    let f_ref = darcy_weisbach_friction(re_ref, GALVANIZED_STEEL_ROUGHNESS_M / d)?;
    let dp_l_ref = f_ref * 0.5 * air.density_kg_m3 * v_ref * v_ref / d;
    assert!((loss.friction_rate_pa_per_m - dp_l_ref).abs() / dp_l_ref < 1.0e-12);
    // Exact Colebrook-White pressure drop for standard air (20 C, eps=0.09 mm, D=400 mm, Q=1 m^3/s)
    // is 1.6346 Pa/m; verify Colebrook residual < 1e-12 and Haaland explicit correlation within 1.5%.
    let cw_residual = 1.0 / loss.friction_factor.sqrt()
        + 2.0
            * (GALVANIZED_STEEL_ROUGHNESS_M / (3.7 * d)
                + 2.51 / (re_ref * loss.friction_factor.sqrt()))
            .log10();
    assert!(cw_residual.abs() < 1.0e-12);
    assert!((loss.friction_rate_pa_per_m - 1.6346).abs() / 1.6346 < 1.0e-3);
    let inv_sqrt_f_haaland =
        -1.8 * ((GALVANIZED_STEEL_ROUGHNESS_M / (3.7 * d)).powf(1.11) + 6.9 / re_ref).log10();
    let f_haaland = 1.0 / (inv_sqrt_f_haaland * inv_sqrt_f_haaland);
    let dp_l_haaland = f_haaland * 0.5 * air.density_kg_m3 * v_ref * v_ref / d;
    assert!(
        (loss.friction_rate_pa_per_m - dp_l_haaland).abs() / dp_l_haaland < 0.015,
        "Haaland parity failed: colebrook={:.4}, haaland={:.4}",
        loss.friction_rate_pa_per_m,
        dp_l_haaland
    );

    // Equal-friction sizing hits target 1.0 Pa/m and reports positive Reynolds number.
    let sized = size_duct_equal_friction(q, 1.0, None, GALVANIZED_STEEL_ROUGHNESS_M, &air)?;
    assert!((sized.friction_rate_pa_per_m - 1.0).abs() < 1.0e-9);
    assert!(sized.reynolds > 1.0e5);
    assert!(sized.friction_factor > 0.01 && sized.friction_factor < 0.03);

    // Rectangular equal-friction sizing rounded up to standard 25 mm and 50 mm increments.
    let rect_sized = size_rectangular_duct_equal_friction(
        q,
        1.0,
        2.0,
        None,
        GALVANIZED_STEEL_ROUGHNESS_M,
        &air,
    )?;
    let rounded_25 = rect_sized
        .shape
        .round_up_to_increment(STANDARD_DUCT_INCREMENT_25MM_M)?;
    let rounded_50 = rect_sized
        .shape
        .round_up_to_increment(STANDARD_DUCT_INCREMENT_50MM_M)?;
    assert!(rounded_25.area_m2()? >= rect_sized.shape.area_m2()?);
    assert!(rounded_50.area_m2()? >= rounded_25.area_m2()?);
    let rounded_loss =
        duct_pressure_loss(rounded_25, 10.0, q, GALVANIZED_STEEL_ROUGHNESS_M, &[], &air)?;
    assert!(rounded_loss.friction_rate_pa_per_m <= 1.0 + 1.0e-9);

    // 3. Static-regain achieves balanced downstream static pressure (< 0.5 Pa residual).
    let sr = size_duct_static_regain(
        10.0,
        0.6,
        12.0,
        &[0.25, 0.35],
        GALVANIZED_STEEL_ROUGHNESS_M,
        DEFAULT_STATIC_REGAIN_FACTOR,
        None,
        None,
        &air,
    )?;
    assert!(
        sr.net_static_change_pa.abs() < 0.5,
        "static-regain residual {} Pa",
        sr.net_static_change_pa
    );
    assert!(sr.reynolds > 1.0e4);

    let run = size_duct_run_static_regain(
        10.5,
        &[
            StaticRegainSection {
                airflow_m3_s: 1.0,
                length_m: 10.0,
                fitting_loss_coeffs: vec![0.2],
                aspect_ratio: None,
            },
            StaticRegainSection {
                airflow_m3_s: 0.5,
                length_m: 8.0,
                fitting_loss_coeffs: vec![0.3],
                aspect_ratio: Some(1.5),
            },
        ],
        GALVANIZED_STEEL_ROUGHNESS_M,
        DEFAULT_STATIC_REGAIN_FACTOR,
        None,
        &air,
    )?;
    for seg in &run {
        assert!(seg.net_static_change_pa.abs() < 0.5);
    }
    Ok(())
}

#[test]
fn supply_duct_tree_sizing_equal_friction_and_static_regain()
-> Result<(), Box<dyn std::error::Error>> {
    // Supply tree topology:
    //   1 (AHU Trunk, L=10m)
    //     ├── 2 (Main Continuation, L=12m)
    //     │     ├── 4 (Terminal A, Q=0.25 m^3/s, L=6m, dP_term=25 Pa)
    //     │     └── 5 (Terminal B, Q=0.35 m^3/s, L=14m, dP_term=30 Pa)  <-- critical path
    //     └── 3 (Side Branch, Q=0.30 m^3/s, L=8m, dP_term=20 Pa)
    let sections = vec![
        DuctTreeSection {
            id: DuctSectionId(1),
            parent: None,
            terminal_airflow_m3_s: 0.0,
            length_m: 10.0,
            fitting_loss_coeffs: vec![0.35],
            terminal_pressure_drop_pa: 0.0,
            aspect_ratio: Some(2.0),
            max_velocity_m_s: Some(8.0),
        },
        DuctTreeSection {
            id: DuctSectionId(2),
            parent: Some(DuctSectionId(1)),
            terminal_airflow_m3_s: 0.0,
            length_m: 12.0,
            fitting_loss_coeffs: vec![0.20],
            terminal_pressure_drop_pa: 0.0,
            aspect_ratio: Some(2.0),
            max_velocity_m_s: Some(7.0),
        },
        DuctTreeSection {
            id: DuctSectionId(3),
            parent: Some(DuctSectionId(1)),
            terminal_airflow_m3_s: 0.30,
            length_m: 8.0,
            fitting_loss_coeffs: vec![0.90, 0.25],
            terminal_pressure_drop_pa: 20.0,
            aspect_ratio: None,
            max_velocity_m_s: Some(5.0),
        },
        DuctTreeSection {
            id: DuctSectionId(4),
            parent: Some(DuctSectionId(2)),
            terminal_airflow_m3_s: 0.25,
            length_m: 6.0,
            fitting_loss_coeffs: vec![0.80],
            terminal_pressure_drop_pa: 25.0,
            aspect_ratio: None,
            max_velocity_m_s: Some(5.0),
        },
        DuctTreeSection {
            id: DuctSectionId(5),
            parent: Some(DuctSectionId(2)),
            terminal_airflow_m3_s: 0.35,
            length_m: 14.0,
            fitting_loss_coeffs: vec![0.45, 0.35],
            terminal_pressure_drop_pa: 30.0,
            aspect_ratio: None,
            max_velocity_m_s: Some(5.0),
        },
    ];

    // Equal-friction with 25 mm standard sheet-metal rounding and AHU internal loss.
    let ef_cfg = DuctTreeConfig {
        method: DuctSizingMethod::EqualFriction {
            target_friction_rate_pa_per_m: 1.0,
        },
        roughness_m: GALVANIZED_STEEL_ROUGHNESS_M,
        default_max_velocity_m_s: Some(8.0),
        size_increment_m: Some(STANDARD_DUCT_INCREMENT_25MM_M),
        fan_total_efficiency: 0.65,
        ahu_internal_loss_pa: 180.0,
        fluid: FluidSpec::air_20c(),
    };
    let ef_sol = size_duct_tree(&sections, &ef_cfg)?;

    assert!((ef_sol.total_airflow_m3_s - 0.90).abs() < 1.0e-12);
    let sec2_ef = ef_sol
        .sections
        .get(&DuctSectionId(2))
        .ok_or("missing section 2")?;
    assert!((sec2_ef.airflow_m3_s - 0.60).abs() < 1.0e-12);
    assert!(ef_sol.all_velocity_compliant);
    assert_eq!(
        ef_sol.critical_path,
        vec![DuctSectionId(1), DuctSectionId(2), DuctSectionId(5)]
    );

    let sec1_ef = ef_sol
        .sections
        .get(&DuctSectionId(1))
        .ok_or("missing section 1")?;
    let sec5_ef = ef_sol
        .sections
        .get(&DuctSectionId(5))
        .ok_or("missing section 5")?;
    let manual_crit_dp =
        180.0 + sec1_ef.section_loss_pa + sec2_ef.section_loss_pa + sec5_ef.section_loss_pa + 30.0;
    assert!((ef_sol.critical_path_static_pressure_pa - manual_crit_dp).abs() < 1.0e-9);
    let expected_fan_w = 0.90 * manual_crit_dp / 0.65;
    assert!((ef_sol.fan_power_w - expected_fan_w).abs() < 1.0e-9);

    // Static-regain on the same tree (continuous sizing): downstream sections achieve near-zero
    // net static pressure drop.
    let sr_cfg = DuctTreeConfig {
        method: DuctSizingMethod::StaticRegain {
            initial_velocity_m_s: 8.0,
            regain_factor: DEFAULT_STATIC_REGAIN_FACTOR,
        },
        roughness_m: GALVANIZED_STEEL_ROUGHNESS_M,
        default_max_velocity_m_s: None,
        size_increment_m: None,
        fan_total_efficiency: 0.70,
        ahu_internal_loss_pa: 150.0,
        fluid: FluidSpec::air_20c(),
    };
    let sr_sol = size_duct_tree(&sections, &sr_cfg)?;
    assert!((sr_sol.total_airflow_m3_s - 0.90).abs() < 1.0e-12);
    assert!(sr_sol.all_velocity_compliant);
    for id in [
        DuctSectionId(2),
        DuctSectionId(3),
        DuctSectionId(4),
        DuctSectionId(5),
    ] {
        let s = sr_sol
            .sections
            .get(&id)
            .ok_or_else(|| format!("missing section {id}"))?;
        if !s.velocity_limited {
            assert!(
                s.net_static_loss_pa.abs() < 0.5,
                "section {id} net static loss {} Pa",
                s.net_static_loss_pa
            );
        }
    }
    assert!(sr_sol.fan_power_w > 0.0);
    Ok(())
}
