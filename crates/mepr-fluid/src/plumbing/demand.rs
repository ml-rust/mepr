//! Fixture-unit to simultaneous peak demand conversion (Hunter-style demand curves).

use crate::error::{FluidError, Result, check_non_negative};

/// Conversion factor from US gallons per minute to cubic meters per second.
pub const GPM_TO_M3_S: f64 = 6.309_019_64e-5;

const L_S_TO_M3_S: f64 = 1.0e-3;

/// International Plumbing Code (IPC) demand for systems predominantly supplying flush tanks,
/// as `(WSFU, GPM)` breakpoints.
///
/// Source: IPC Appendix E, Table E103.3(3) "Table for Estimating Demand", flush-tank column.
/// The `(0, 0)` anchor is not a published row. The published 140 and 160 WSFU rows replace the
/// unpublished 150 WSFU value.
pub const IPC_FLUSH_TANK_TABLE_GPM: &[(f64, f64)] = &[
    (0.0, 0.0),
    (1.0, 3.0),
    (2.0, 5.0),
    (3.0, 6.5),
    (4.0, 8.0),
    (5.0, 9.4),
    (6.0, 10.7),
    (8.0, 12.8),
    (10.0, 14.6),
    (15.0, 17.5),
    (20.0, 19.6),
    (30.0, 23.3),
    (40.0, 26.3),
    (50.0, 29.1),
    (60.0, 32.0),
    (80.0, 38.0),
    (100.0, 43.5),
    (140.0, 52.5),
    (160.0, 57.0),
    (200.0, 65.0),
    (300.0, 85.0),
    (400.0, 105.0),
    (500.0, 124.0),
    (1000.0, 208.0),
    (2000.0, 325.0),
    (3000.0, 433.0),
];

/// International Plumbing Code (IPC) demand for systems predominantly supplying flushometer
/// valves, as `(WSFU, GPM)` breakpoints.
///
/// Source: IPC Appendix E, Table E103.3(3) "Table for Estimating Demand", flush-valve column.
/// The `(0, 0)` anchor is not a published row. The published 140 and 160 WSFU rows replace the
/// unpublished 150 WSFU value.
pub const IPC_FLUSH_VALVE_TABLE_GPM: &[(f64, f64)] = &[
    (0.0, 0.0),
    (5.0, 15.0),
    (10.0, 27.0),
    (15.0, 31.0),
    (20.0, 35.0),
    (30.0, 42.0),
    (40.0, 46.0),
    (50.0, 50.0),
    (60.0, 54.0),
    (80.0, 61.2),
    (100.0, 67.5),
    (140.0, 77.0),
    (160.0, 81.0),
    (200.0, 90.0),
    (300.0, 108.0),
    (400.0, 127.0),
    (500.0, 143.0),
    (1000.0, 208.0),
    (2000.0, 325.0),
    (3000.0, 433.0),
];

/// Simplified EN 806-3 loading-unit `(LU, L/s)` breakpoints.
///
/// Approximate; not verified against EN 806-3:2006 Annex B Figure B.1, which also depends on the
/// largest single loading unit.
pub const EN_806_3_TABLE_L_S: &[(f64, f64)] = &[
    (0.0, 0.0),
    (1.0, 0.10),
    (2.0, 0.15),
    (3.0, 0.20),
    (4.0, 0.23),
    (5.0, 0.26),
    (8.0, 0.35),
    (10.0, 0.40),
    (15.0, 0.50),
    (20.0, 0.58),
    (30.0, 0.72),
    (50.0, 0.94),
    (80.0, 1.20),
    (100.0, 1.35),
    (150.0, 1.65),
    (200.0, 1.90),
    (300.0, 2.35),
    (500.0, 3.05),
    (1000.0, 4.40),
    (2000.0, 6.40),
];

/// User-supplied demand table of `(fixture units, flow in m^3/s)` breakpoints.
///
/// Lookup is piecewise linear and extrapolates above the last breakpoint with the final slope.
#[derive(Debug, Clone, PartialEq)]
pub struct DemandTable {
    points: Vec<(f64, f64)>,
}

impl DemandTable {
    /// Creates a table from `(fixture units, flow in m^3/s)` breakpoints.
    ///
    /// Requires at least two points, finite non-negative values, strictly increasing fixture
    /// units, and non-decreasing flow.
    pub fn new(points: Vec<(f64, f64)>) -> Result<Self> {
        if points.len() < 2 {
            return Err(FluidError::InvalidParameter(
                "demand table must contain at least two points".to_string(),
            ));
        }
        for &(units, flow) in &points {
            check_non_negative(units, "demand table fixture units")?;
            check_non_negative(flow, "demand table flow_m3_s")?;
        }
        for pair in points.windows(2) {
            if pair[1].0 <= pair[0].0 {
                return Err(FluidError::InvalidParameter(
                    "demand table fixture units must be strictly increasing".to_string(),
                ));
            }
            if pair[1].1 < pair[0].1 {
                return Err(FluidError::InvalidParameter(
                    "demand table flow must be non-decreasing".to_string(),
                ));
            }
        }
        Ok(Self { points })
    }

    /// Returns the `(fixture units, flow in m^3/s)` breakpoints.
    #[must_use]
    pub fn points(&self) -> &[(f64, f64)] {
        &self.points
    }
}

/// Fixture-unit demand curve used to convert accumulated units to peak simultaneous flow.
#[derive(Debug, Clone, PartialEq)]
pub enum FixtureDemandCurve {
    /// IPC Appendix E, Table E103.3(3), predominantly flush tanks (units in WSFU, flow in GPM).
    IpcFlushTank,
    /// IPC Appendix E, Table E103.3(3), predominantly flushometer valves (WSFU, GPM).
    IpcFlushValve,
    /// Simplified EN 806-3 loading units (flow in L/s).
    ///
    /// Approximate; not verified against EN 806-3:2006 Annex B Figure B.1, which also depends on
    /// the largest single loading unit.
    En806_3,
    /// User-supplied table in `m^3/s`.
    Custom(DemandTable),
}

/// Converts accumulated fixture units (`>= 0`, finite) to simultaneous peak flow in `m^3/s`.
///
/// Interpolates linearly between breakpoints and extrapolates above the last breakpoint with the
/// final segment slope. Returns an error for negative or non-finite `units`.
pub fn fixture_units_to_flow_m3_s(curve: &FixtureDemandCurve, units: f64) -> Result<f64> {
    check_non_negative(units, "fixture units")?;
    let (table, scale) = match curve {
        FixtureDemandCurve::IpcFlushTank => (IPC_FLUSH_TANK_TABLE_GPM, GPM_TO_M3_S),
        FixtureDemandCurve::IpcFlushValve => (IPC_FLUSH_VALVE_TABLE_GPM, GPM_TO_M3_S),
        FixtureDemandCurve::En806_3 => (EN_806_3_TABLE_L_S, L_S_TO_M3_S),
        FixtureDemandCurve::Custom(t) => (t.points(), 1.0),
    };
    Ok(piecewise_linear_lookup(table, units) * scale)
}

fn piecewise_linear_lookup(table: &[(f64, f64)], x: f64) -> f64 {
    let Some(&(x0, y0)) = table.first() else {
        return 0.0;
    };
    if x <= x0 {
        return y0;
    }
    for pair in table.windows(2) {
        let (xa, ya) = pair[0];
        let (xb, yb) = pair[1];
        if x <= xb {
            return ya + (x - xa) / (xb - xa) * (yb - ya);
        }
    }
    if let [.., (xa, ya), (xb, yb)] = *table {
        return yb + (yb - ya) / (xb - xa) * (x - xb);
    }
    y0
}

#[cfg(test)]
mod tests {
    use super::{
        DemandTable, FixtureDemandCurve, GPM_TO_M3_S, IPC_FLUSH_TANK_TABLE_GPM,
        IPC_FLUSH_VALVE_TABLE_GPM, fixture_units_to_flow_m3_s,
    };
    use crate::error::Result;

    /// Published IPC Table E103.3(3) flush-tank breakpoints, typed independently of the shipped
    /// constant so a transcription change fails here.
    const TANK_PINS: [(f64, f64); 26] = [
        (0.0, 0.0),
        (1.0, 3.0),
        (2.0, 5.0),
        (3.0, 6.5),
        (4.0, 8.0),
        (5.0, 9.4),
        (6.0, 10.7),
        (8.0, 12.8),
        (10.0, 14.6),
        (15.0, 17.5),
        (20.0, 19.6),
        (30.0, 23.3),
        (40.0, 26.3),
        (50.0, 29.1),
        (60.0, 32.0),
        (80.0, 38.0),
        (100.0, 43.5),
        (140.0, 52.5),
        (160.0, 57.0),
        (200.0, 65.0),
        (300.0, 85.0),
        (400.0, 105.0),
        (500.0, 124.0),
        (1000.0, 208.0),
        (2000.0, 325.0),
        (3000.0, 433.0),
    ];

    /// Published IPC Table E103.3(3) flush-valve breakpoints.
    const VALVE_PINS: [(f64, f64); 20] = [
        (0.0, 0.0),
        (5.0, 15.0),
        (10.0, 27.0),
        (15.0, 31.0),
        (20.0, 35.0),
        (30.0, 42.0),
        (40.0, 46.0),
        (50.0, 50.0),
        (60.0, 54.0),
        (80.0, 61.2),
        (100.0, 67.5),
        (140.0, 77.0),
        (160.0, 81.0),
        (200.0, 90.0),
        (300.0, 108.0),
        (400.0, 127.0),
        (500.0, 143.0),
        (1000.0, 208.0),
        (2000.0, 325.0),
        (3000.0, 433.0),
    ];

    #[test]
    fn shipped_tables_match_pinned_breakpoints() {
        assert_eq!(IPC_FLUSH_TANK_TABLE_GPM, TANK_PINS.as_slice());
        assert_eq!(IPC_FLUSH_VALVE_TABLE_GPM, VALVE_PINS.as_slice());
    }

    #[test]
    fn every_ipc_breakpoint_round_trips_gpm() -> Result<()> {
        for (curve, pins) in [
            (FixtureDemandCurve::IpcFlushTank, TANK_PINS.as_slice()),
            (FixtureDemandCurve::IpcFlushValve, VALVE_PINS.as_slice()),
        ] {
            for &(wsfu, gpm) in pins {
                let q = fixture_units_to_flow_m3_s(&curve, wsfu)?;
                assert!(
                    (q - gpm * GPM_TO_M3_S).abs() < 1.0e-12,
                    "{curve:?} {wsfu} WSFU: {q} vs {} m^3/s",
                    gpm * GPM_TO_M3_S
                );
            }
        }
        Ok(())
    }

    #[test]
    fn interpolation_midpoint_is_arithmetic_mean() -> Result<()> {
        // Flush tank: 8 WSFU = 12.8 GPM, 10 WSFU = 14.6 GPM, so 9 WSFU = 13.7 GPM.
        let q = fixture_units_to_flow_m3_s(&FixtureDemandCurve::IpcFlushTank, 9.0)?;
        assert!((q - (12.8 + 14.6) / 2.0 * GPM_TO_M3_S).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn extrapolates_above_last_breakpoint_with_final_slope() -> Result<()> {
        // Final slope (433 - 325) GPM / 1000 WSFU = 0.108 GPM/WSFU; 4000 WSFU = 433 + 108 GPM.
        let q = fixture_units_to_flow_m3_s(&FixtureDemandCurve::IpcFlushTank, 4000.0)?;
        assert!((q - 541.0 * GPM_TO_M3_S).abs() < 1.0e-12);
        // EN 806-3 final slope (6.40 - 4.40) L/s / 1000 LU: 3000 LU = 8.40 L/s.
        let q = fixture_units_to_flow_m3_s(&FixtureDemandCurve::En806_3, 3000.0)?;
        assert!((q - 8.40e-3).abs() < 1.0e-12);
        Ok(())
    }

    #[test]
    fn en_806_3_breakpoint_and_zero() -> Result<()> {
        let q = fixture_units_to_flow_m3_s(&FixtureDemandCurve::En806_3, 100.0)?;
        assert!((q - 1.35e-3).abs() < 1.0e-15);
        assert_eq!(
            fixture_units_to_flow_m3_s(&FixtureDemandCurve::IpcFlushValve, 0.0)?,
            0.0
        );
        Ok(())
    }

    #[test]
    fn rejects_nan_infinite_and_negative_units() {
        for curve in [
            FixtureDemandCurve::IpcFlushTank,
            FixtureDemandCurve::IpcFlushValve,
            FixtureDemandCurve::En806_3,
        ] {
            for bad in [f64::NAN, -1.0, -1.0e-12, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(fixture_units_to_flow_m3_s(&curve, bad).is_err());
            }
        }
    }

    #[test]
    fn custom_table_interpolates_and_validates() -> Result<()> {
        let table = DemandTable::new(vec![(0.0, 0.0), (10.0, 1.0e-3), (20.0, 3.0e-3)])?;
        let curve = FixtureDemandCurve::Custom(table);
        let mid = fixture_units_to_flow_m3_s(&curve, 15.0)?;
        assert!((mid - 2.0e-3).abs() < 1.0e-15);
        // Final slope 2e-4 per unit: 30 units = 3e-3 + 2e-3.
        let ext = fixture_units_to_flow_m3_s(&curve, 30.0)?;
        assert!((ext - 5.0e-3).abs() < 1.0e-15);

        assert!(DemandTable::new(vec![(0.0, 0.0)]).is_err());
        assert!(DemandTable::new(vec![(0.0, 0.0), (0.0, 1.0)]).is_err());
        assert!(DemandTable::new(vec![(0.0, 1.0), (1.0, 0.5)]).is_err());
        assert!(DemandTable::new(vec![(0.0, 0.0), (f64::NAN, 1.0)]).is_err());
        assert!(DemandTable::new(vec![(0.0, -1.0), (1.0, 1.0)]).is_err());
        Ok(())
    }
}
