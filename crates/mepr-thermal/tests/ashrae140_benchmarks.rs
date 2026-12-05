//! Worked ASHRAE Standard 140 (BESTEST Case 600 / Case 900) and steady-state envelope energy
//! balance analytical benchmarks for `mepr-thermal`.

use mepr_core::{
    MoistAirState, enthalpy_kj_per_kg, humidity_ratio_from_rh, specific_volume_m3_per_kg,
};
use mepr_thermal::{
    ConductionTimeSeries, FloorElement, GlazingAssembly, GlazingElement, InternalLoad,
    MaterialLayer, OpaqueAssembly, OpaqueWall, RadiantTimeFactors, RoofElement, RtsConfig,
    SurfaceFilm, SurfaceOrientation, ThermalMass, ThermalZone, ZoneEnvelope, design_heating_load,
    hourly_clear_sky_irradiance, solve_rts,
};

/// Builds the ASHRAE Standard 140 Case 600 (lightweight) shoebox test cell:
/// 8 m (E-W) x 6 m (N-S) x 2.7 m high, 48 m^2 floor, 12 m^2 south-facing glazing.
fn build_ashrae140_case600_envelope(
    solar_absorptance: f64,
    mass: ThermalMass,
) -> Result<ZoneEnvelope, Box<dyn std::error::Error>> {
    // Wall: 9 mm wood siding + 66 mm fiberglass quilt + 12 mm plasterboard
    let wall_assembly = OpaqueAssembly::new(
        "ASHRAE140-Wall",
        vec![
            MaterialLayer::new("wood_siding", 0.009, 0.140, 530.0, 900.0)?,
            MaterialLayer::new("fiberglass_quilt", 0.066, 0.040, 12.0, 840.0)?,
            MaterialLayer::new("plasterboard", 0.012, 0.160, 950.0, 840.0)?,
        ],
        SurfaceFilm::ashrae_wall_summer(),
    )?;

    // Roof: 19 mm roofdeck + 111.8 mm fiberglass quilt + 10 mm plasterboard
    let roof_assembly = OpaqueAssembly::new(
        "ASHRAE140-Roof",
        vec![
            MaterialLayer::new("roofdeck", 0.019, 0.140, 530.0, 900.0)?,
            MaterialLayer::new("fiberglass_quilt", 0.1118, 0.040, 12.0, 840.0)?,
            MaterialLayer::new("plasterboard", 0.010, 0.160, 950.0, 840.0)?,
        ],
        SurfaceFilm::ashrae_roof_summer(),
    )?;

    // Floor: insulated underfloor over ambient boundary
    let floor_assembly = OpaqueAssembly::new(
        "ASHRAE140-Floor",
        vec![
            MaterialLayer::new("insulation", 1.003, 0.040, 12.0, 840.0)?,
            MaterialLayer::new("timber_floor", 0.025, 0.140, 650.0, 1200.0)?,
        ],
        SurfaceFilm::new(0.16, 0.044)?,
    )?;

    // South glazing: 12 m^2 double clear glass (U = 3.0 W/(m^2*K), SHGC = 0.789)
    let glazing = GlazingAssembly::from_shgc("ASHRAE140-DoubleClear", 3.0, 0.789, 0.74)?;

    let mut north = OpaqueWall::vertical(
        "North",
        wall_assembly.clone(),
        8.0 * 2.7,
        0.0,
        solar_absorptance,
    )?;
    let mut east = OpaqueWall::vertical(
        "East",
        wall_assembly.clone(),
        6.0 * 2.7,
        90.0,
        solar_absorptance,
    )?;
    let mut south = OpaqueWall::vertical(
        "South",
        wall_assembly.clone(),
        8.0 * 2.7 - 12.0,
        180.0,
        solar_absorptance,
    )?;
    let mut west =
        OpaqueWall::vertical("West", wall_assembly, 6.0 * 2.7, 270.0, solar_absorptance)?;
    north.thermal_mass = Some(mass);
    east.thermal_mass = Some(mass);
    south.thermal_mass = Some(mass);
    west.thermal_mass = Some(mass);

    let mut roof = RoofElement::flat("Roof", roof_assembly, 48.0, solar_absorptance)?;
    roof.thermal_mass = Some(mass);

    let mut env = ZoneEnvelope::new();
    env.walls.extend([north, east, south, west]);
    env.roofs.push(roof);
    env.glazing
        .push(GlazingElement::window("SouthWindow", glazing, 12.0, 180.0)?);
    env.floors
        .push(FloorElement::exposed("Floor", floor_assembly, 48.0)?);
    env.validate()?;
    Ok(env)
}

#[test]
fn ashrae140_steady_state_heating_and_cooling_balance_matches_closed_form()
-> Result<(), Box<dyn std::error::Error>> {
    // Zero solar absorptance and zero glazing SHGC isolate exact steady-state transmission,
    // internal gains, and psychrometric ventilation balance.
    let mut env = build_ashrae140_case600_envelope(0.0, ThermalMass::Lightweight)?;
    env.glazing
        .get_mut(0)
        .ok_or("missing south glazing")?
        .assembly = GlazingAssembly::from_shgc("NoSolar", 3.0, 0.0, 0.0)?;

    let internal = InternalLoad {
        occupants: 2.0,
        sensible_per_person_w: 75.0,
        latent_per_person_w: 55.0,
        occupancy_schedule: [1.0; 24],
        lighting_w: 200.0,
        lighting_schedule: [1.0; 24],
        equipment_w: 150.0,
        equipment_latent_w: 40.0,
        equipment_schedule: [1.0; 24],
    };

    let t_in_cool = 24.0;
    let rh_in_cool = 0.50;
    let t_in_heat = 20.0;
    let t_out_cool = 34.0;
    let rh_out_cool = 0.60;
    let t_out_heat = -5.0;
    let v_vent = 0.02; // m^3/s
    let v_inf = 0.01; // m^3/s

    let zone = ThermalZone::new(
        "ASHRAE140-Steady",
        env.clone(),
        48.0,
        t_in_cool,
        rh_in_cool,
        t_in_heat,
        internal,
        v_vent,
        v_inf,
    )?;

    let cfg = RtsConfig {
        elevation_m: 0.0,
        outdoor_cooling_db_c: t_out_cool,
        outdoor_cooling_wb_c: 26.0,
        daily_temp_range_c: 0.0,
        outdoor_heating_db_c: t_out_heat,
        outdoor_hourly_db_c: Some([t_out_cool; 24]),
        outdoor_hourly_rh: Some([rh_out_cool; 24]),
        roof_long_wave_drop_k: 0.0,
        wall_cts: ConductionTimeSeries::Lightweight,
        roof_cts: ConductionTimeSeries::Lightweight,
        non_solar_rtf: RadiantTimeFactors::NonSolarLightweight,
        solar_rtf: RadiantTimeFactors::SolarLightweight,
        ..RtsConfig::default()
    };

    // Closed-form sum(U * A) across walls, roof, glazing, and exposed floor.
    let mut ua_total = 0.0;
    for w in &env.walls {
        ua_total += w.assembly.u_value()? * w.area_m2;
    }
    for r in &env.roofs {
        ua_total += r.assembly.u_value()? * r.area_m2;
    }
    for g in &env.glazing {
        ua_total += g.assembly.u_value_w_m2_k * g.area_m2;
    }
    for f in &env.floors {
        ua_total += f.ua_w_per_k()?;
    }

    // 1. Steady-state heating load: Q_heat = sum(UA) * (T_in - T_out) + Q_vent_heat.
    let p_pa = cfg.atmospheric_pressure_pa()?;
    let v_out_heat = specific_volume_m3_per_kg(t_out_heat, 0.0, p_pa)?;
    let m_da_heat = (v_vent + v_inf) / v_out_heat;
    let q_vent_heat_ref = m_da_heat
        * 1000.0
        * (enthalpy_kj_per_kg(t_in_heat, 0.0) - enthalpy_kj_per_kg(t_out_heat, 0.0));
    let q_heat_ref = ua_total * (t_in_heat - t_out_heat) + q_vent_heat_ref;
    let q_heat = design_heating_load(&zone, &cfg)?;
    assert!(
        (q_heat - q_heat_ref).abs() / q_heat_ref < 1.0e-9,
        "heating balance mismatch: got {q_heat}, ref {q_heat_ref}"
    );

    // 2. Steady-state cooling load: Q_sens = sum(UA)*(T_out - T_in) + Q_int_sens + Q_vent_sens,
    //    Q_lat = Q_int_lat + Q_vent_lat.
    let summary = solve_rts(&zone, &cfg)?;
    let q_env_ref = ua_total * (t_out_cool - t_in_cool);
    let q_int_sens_ref = 2.0 * 75.0 + 200.0 + 150.0;
    let q_int_lat_ref = 2.0 * 55.0 + 40.0;

    let in_state = MoistAirState::from_db_rh(t_in_cool, rh_in_cool, p_pa)?;
    let w_out = humidity_ratio_from_rh(t_out_cool, rh_out_cool, p_pa)?;
    let m_da_cool = (v_vent + v_inf) / specific_volume_m3_per_kg(t_out_cool, w_out, p_pa)?;
    let h_in = enthalpy_kj_per_kg(t_in_cool, in_state.humidity_ratio);
    let h_out = enthalpy_kj_per_kg(t_out_cool, w_out);
    let h_out_win = enthalpy_kj_per_kg(t_out_cool, in_state.humidity_ratio);
    let q_vent_sens_ref = m_da_cool * 1000.0 * (h_out_win - h_in);
    let q_vent_lat_ref = m_da_cool * 1000.0 * (h_out - h_out_win);
    let q_total_ref = q_env_ref + q_int_sens_ref + q_vent_sens_ref + q_int_lat_ref + q_vent_lat_ref;

    for h in &summary.hourly {
        assert!((h.envelope_w - q_env_ref).abs() / q_env_ref < 1.0e-6);
        assert!(h.solar_w.abs() < 1.0e-12);
        assert!((h.internal_sensible_w - q_int_sens_ref).abs() / q_int_sens_ref < 1.0e-6);
        assert!((h.internal_latent_w - q_int_lat_ref).abs() / q_int_lat_ref < 1.0e-6);
        assert!((h.ventilation_sensible_w - q_vent_sens_ref).abs() / q_vent_sens_ref < 1.0e-6);
        assert!((h.ventilation_latent_w - q_vent_lat_ref).abs() / q_vent_lat_ref < 1.0e-6);
        assert!((h.total_w - q_total_ref).abs() / q_total_ref < 1.0e-6);
    }
    Ok(())
}

#[test]
fn ashrae140_solar_24h_energy_conservation_and_case600_vs_case900_thermal_mass()
-> Result<(), Box<dyn std::error::Error>> {
    let env_light = build_ashrae140_case600_envelope(0.6, ThermalMass::Lightweight)?;
    let env_heavy = build_ashrae140_case600_envelope(0.6, ThermalMass::Heavyweight)?;

    let internal = InternalLoad {
        equipment_w: 200.0,
        equipment_schedule: [1.0; 24],
        ..InternalLoad::default()
    };

    let zone_light = ThermalZone::new(
        "ASHRAE140-Case600",
        env_light,
        48.0,
        27.0,
        0.50,
        20.0,
        internal.clone(),
        0.0,
        0.018, // 0.5 ACH * 129.6 m^3 / 3600 s
    )?;
    let zone_heavy = ThermalZone::new(
        "ASHRAE140-Case900",
        env_heavy,
        48.0,
        27.0,
        0.50,
        20.0,
        internal,
        0.0,
        0.018,
    )?;

    let cfg_light = RtsConfig {
        latitude_deg: 39.8,
        longitude_deg: -104.9,
        elevation_m: 1609.0,
        day_of_year: 202,
        outdoor_cooling_db_c: 34.0,
        outdoor_cooling_wb_c: 17.0,
        daily_temp_range_c: 14.0,
        outdoor_heating_db_c: -15.0,
        wall_cts: ConductionTimeSeries::Lightweight,
        roof_cts: ConductionTimeSeries::Lightweight,
        non_solar_rtf: RadiantTimeFactors::NonSolarLightweight,
        solar_rtf: RadiantTimeFactors::SolarLightweight,
        ..RtsConfig::default()
    };
    let cfg_heavy = RtsConfig {
        wall_cts: ConductionTimeSeries::Heavyweight,
        roof_cts: ConductionTimeSeries::Heavyweight,
        non_solar_rtf: RadiantTimeFactors::NonSolarHeavyweight,
        solar_rtf: RadiantTimeFactors::SolarHeavyweight,
        ..cfg_light.clone()
    };

    let sol_light = solve_rts(&zone_light, &cfg_light)?;
    let sol_heavy = solve_rts(&zone_heavy, &cfg_heavy)?;

    // Exact 24-hour glazing solar gain conservation: sum(solar_load) == sum(A * SHGC * I_south).
    let south_orient = SurfaceOrientation::new(90.0, 180.0)?;
    let south_irr = hourly_clear_sky_irradiance(
        cfg_light.latitude_deg,
        cfg_light.longitude_deg,
        cfg_light.day_of_year,
        south_orient,
        cfg_light.ground_reflectance,
        &cfg_light.clear_sky_model,
    )?;
    let expected_solar_24h: f64 = south_irr
        .iter()
        .map(|s| 12.0 * 0.789 * s.total_tilted_w_m2)
        .sum();
    let actual_solar_light_24h: f64 = sol_light.hourly.iter().map(|h| h.solar_w).sum();
    let actual_solar_heavy_24h: f64 = sol_heavy.hourly.iter().map(|h| h.solar_w).sum();

    assert!(expected_solar_24h > 1.0e4);
    assert!((actual_solar_light_24h - expected_solar_24h).abs() / expected_solar_24h < 1.0e-6);
    assert!((actual_solar_heavy_24h - expected_solar_24h).abs() / expected_solar_24h < 1.0e-6);

    // Case 600 vs Case 900: identical 24-hour total cooling energy, lower peak sensible load
    // for heavyweight thermal mass.
    assert!(
        (sol_light.total_cooling_24h_wh - sol_heavy.total_cooling_24h_wh).abs()
            / sol_light.total_cooling_24h_wh.abs().max(1.0)
            < 1.0e-6
    );
    assert!(
        sol_heavy.peak_sensible_w < sol_light.peak_sensible_w,
        "heavyweight peak {} W should be below lightweight peak {} W",
        sol_heavy.peak_sensible_w,
        sol_light.peak_sensible_w
    );
    assert!(sol_heavy.peak_sensible_hour >= sol_light.peak_sensible_hour);
    Ok(())
}
