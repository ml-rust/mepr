//! Config-driven regional climate design conditions and envelope thermal transfer limits.

use serde::{Deserialize, Serialize};

use crate::error::{MeprError, check_non_empty, check_positive, check_range};
use crate::psychro::{MoistAirState, STANDARD_ATMOSPHERIC_PA};

/// Country-agnostic climate design conditions and optional envelope OTTV limit loaded from JSON.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClimateDesignPack {
    /// Unique identifier for the climate design pack.
    pub id: String,
    /// Descriptive climate zone or site label.
    pub location: String,
    /// Site latitude in decimal degrees (`-90.0..=90.0`, positive north).
    pub latitude_deg: f64,
    /// Site elevation above mean sea level in meters (`-500.0..=9000.0`).
    pub elevation_m: f64,
    /// Outdoor cooling design dry-bulb temperature in degrees Celsius (`°C`).
    pub cooling_db_c: f64,
    /// Outdoor coincident cooling design wet-bulb temperature in degrees Celsius (`°C`).
    pub cooling_wb_c: f64,
    /// Outdoor heating design dry-bulb temperature in degrees Celsius (`°C`).
    pub heating_db_c: f64,
    /// Indoor cooling design dry-bulb temperature setpoint in degrees Celsius (`°C`).
    pub indoor_cooling_db_c: f64,
    /// Indoor cooling design relative humidity as a dimensionless fraction in `0.0..=1.0`.
    pub indoor_cooling_rh: f64,
    /// Optional maximum Overall Thermal Transfer Value (OTTV) limit in `W/m^2`.
    pub max_ottv_w_m2: Option<f64>,
}

impl ClimateDesignPack {
    /// Parses a [`ClimateDesignPack`] from a JSON string and validates all parameters.
    pub fn from_json_str(json: &str) -> Result<Self, MeprError> {
        let pack: Self = serde_json::from_str(json)?;
        pack.validate()?;
        Ok(pack)
    }

    /// Validates and serializes this [`ClimateDesignPack`] to a JSON string.
    pub fn to_json_string(&self) -> Result<String, MeprError> {
        self.validate()?;
        Ok(serde_json::to_string(self)?)
    }

    /// Validates physical bounds and thermodynamic consistency of all design pack fields.
    pub fn validate(&self) -> Result<(), MeprError> {
        check_non_empty(&self.id, "id")?;
        check_non_empty(&self.location, "location")?;
        check_range(self.latitude_deg, -90.0, 90.0, "latitude_deg")?;
        check_range(self.elevation_m, -500.0, 9000.0, "elevation_m")?;
        check_range(self.cooling_db_c, -100.0, 100.0, "cooling_db_c")?;
        check_range(self.cooling_wb_c, -100.0, 100.0, "cooling_wb_c")?;
        check_range(self.heating_db_c, -100.0, 100.0, "heating_db_c")?;
        check_range(
            self.indoor_cooling_db_c,
            -100.0,
            100.0,
            "indoor_cooling_db_c",
        )?;
        check_range(self.indoor_cooling_rh, 0.0, 1.0, "indoor_cooling_rh")?;

        if self.cooling_wb_c > self.cooling_db_c {
            return Err(MeprError::InvalidParameter(format!(
                "cooling_wb_c ({}) must not exceed cooling_db_c ({})",
                self.cooling_wb_c, self.cooling_db_c
            )));
        }
        if self.heating_db_c > self.cooling_db_c {
            return Err(MeprError::InvalidParameter(format!(
                "heating_db_c ({}) must not exceed cooling_db_c ({})",
                self.heating_db_c, self.cooling_db_c
            )));
        }
        if let Some(max_ottv) = self.max_ottv_w_m2 {
            check_positive(max_ottv, "max_ottv_w_m2")?;
        }
        Ok(())
    }

    /// Computes standard atmospheric pressure at site elevation in pascals (`Pa`) per ASHRAE
    /// Fundamentals (Chapter 1, Equation 3).
    pub fn atmospheric_pressure_pa(&self) -> Result<f64, MeprError> {
        self.validate()?;
        let factor = 1.0 - 2.255_77e-5 * self.elevation_m;
        Ok(STANDARD_ATMOSPHERIC_PA * factor.powf(5.2559))
    }

    /// Computes the indoor cooling design [`MoistAirState`] at site atmospheric pressure.
    pub fn indoor_cooling_air_state(&self) -> Result<MoistAirState, MeprError> {
        let p_pa = self.atmospheric_pressure_pa()?;
        MoistAirState::from_db_rh(self.indoor_cooling_db_c, self.indoor_cooling_rh, p_pa)
    }

    /// Returns a generic mid-latitude temperate reference climate design pack at sea level.
    #[must_use]
    pub fn iso_temperate_baseline() -> Self {
        Self {
            id: "iso-temperate-baseline".to_string(),
            location: "Temperate Reference Baseline (45N, Sea Level)".to_string(),
            latitude_deg: 45.0,
            elevation_m: 0.0,
            cooling_db_c: 32.0,
            cooling_wb_c: 21.0,
            heating_db_c: -10.0,
            indoor_cooling_db_c: 24.0,
            indoor_cooling_rh: 0.50,
            max_ottv_w_m2: None,
        }
    }

    /// Returns a generic equatorial humid sample design pack with an illustrative OTTV cap.
    #[must_use]
    pub fn tropical_humid_sample() -> Self {
        Self {
            id: "tropical-humid-sample".to_string(),
            location: "Tropical Humid Reference (1N, Sea Level)".to_string(),
            latitude_deg: 1.0,
            elevation_m: 0.0,
            cooling_db_c: 34.0,
            cooling_wb_c: 27.0,
            heating_db_c: 22.0,
            indoor_cooling_db_c: 24.0,
            indoor_cooling_rh: 0.55,
            max_ottv_w_m2: Some(50.0),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ClimateDesignPack;
    use crate::error::MeprError;

    #[test]
    fn climate_design_pack_json_roundtrip_and_derived_air_state() -> Result<(), MeprError> {
        let temperate = ClimateDesignPack::iso_temperate_baseline();
        temperate.validate()?;
        let json_t = temperate.to_json_string()?;
        let decoded_t = ClimateDesignPack::from_json_str(&json_t)?;
        assert_eq!(decoded_t, temperate);
        assert!((decoded_t.atmospheric_pressure_pa()? - 101_325.0).abs() < 1.0e-6);

        let tropical = ClimateDesignPack::tropical_humid_sample();
        tropical.validate()?;
        let json_h = tropical.to_json_string()?;
        let decoded_h = ClimateDesignPack::from_json_str(&json_h)?;
        assert_eq!(decoded_h, tropical);
        assert_eq!(decoded_h.max_ottv_w_m2, Some(50.0));

        let indoor = decoded_h.indoor_cooling_air_state()?;
        assert!((indoor.dry_bulb_c - 24.0).abs() < 1.0e-12);
        assert!((indoor.rel_humidity - 0.55).abs() < 1.0e-12);
        assert!(indoor.humidity_ratio > 0.01);
        Ok(())
    }

    #[test]
    fn climate_design_pack_rejects_invalid_json_and_parameters() {
        assert!(matches!(
            ClimateDesignPack::from_json_str("{not valid json"),
            Err(MeprError::Json(_))
        ));

        let mut empty_id = ClimateDesignPack::iso_temperate_baseline();
        empty_id.id = "  ".to_string();
        assert!(matches!(
            empty_id.validate(),
            Err(MeprError::InvalidParameter(_))
        ));

        let mut bad_lat = ClimateDesignPack::iso_temperate_baseline();
        bad_lat.latitude_deg = 91.0;
        assert!(matches!(bad_lat.validate(), Err(MeprError::OutOfRange(_))));

        let mut bad_rh = ClimateDesignPack::iso_temperate_baseline();
        bad_rh.indoor_cooling_rh = 1.2;
        assert!(matches!(bad_rh.validate(), Err(MeprError::OutOfRange(_))));

        let mut bad_wb = ClimateDesignPack::iso_temperate_baseline();
        bad_wb.cooling_wb_c = bad_wb.cooling_db_c + 1.0;
        assert!(matches!(
            bad_wb.validate(),
            Err(MeprError::InvalidParameter(_))
        ));

        let mut bad_heating = ClimateDesignPack::iso_temperate_baseline();
        bad_heating.heating_db_c = bad_heating.cooling_db_c + 2.0;
        assert!(matches!(
            bad_heating.validate(),
            Err(MeprError::InvalidParameter(_))
        ));

        let mut bad_ottv = ClimateDesignPack::tropical_humid_sample();
        bad_ottv.max_ottv_w_m2 = Some(0.0);
        assert!(matches!(
            bad_ottv.validate(),
            Err(MeprError::InvalidParameter(_))
        ));

        let mut nan_elev = ClimateDesignPack::iso_temperate_baseline();
        nan_elev.elevation_m = f64::NAN;
        assert!(matches!(
            nan_elev.validate(),
            Err(MeprError::InvalidParameter(_))
        ));
    }
}
