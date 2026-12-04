//! Config-driven fire protection hazard classifications and design criteria loaded from JSON.

use std::collections::HashSet;

use serde::{Deserialize, Serialize};

use crate::error::{FireError, Result, check_non_empty, check_non_negative, check_positive};

const REFERENCE_HAZARDS_JSON: &str = include_str!("../packs/fire-hazards-reference.json");

/// Design density, remote area, head pressure, hose allowance, and duration criteria for one
/// fire hazard occupancy class.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HazardClassSpec {
    /// Unique hazard class identifier (for example `"light_hazard"` or `"ordinary_hazard_2"`).
    pub id: String,
    /// Human-readable hazard classification name.
    pub name: String,
    /// Design discharge density in `mm/min` (`> 0`, equivalent to `L/(min*m^2)`).
    pub design_density_mm_min: f64,
    /// Hydraulically most remote design area of operation in `m^2` (`> 0`).
    pub remote_area_m2: f64,
    /// Maximum floor coverage area permitted per sprinkler head in `m^2` (`> 0`).
    pub max_coverage_per_head_m2: f64,
    /// Minimum required operating gauge pressure at any sprinkler head in `bar` (`>= 0`).
    pub min_operating_pressure_bar: f64,
    /// Combined inside and outside hose stream allowance in `L/min` (`>= 0`).
    pub hose_stream_allowance_l_min: f64,
    /// Required water supply duration in `min` (`> 0`).
    pub duration_min: f64,
}

impl HazardClassSpec {
    /// Checks that all fields are finite and satisfy physical bounds.
    pub fn validate(&self) -> Result<()> {
        check_non_empty(&self.id, "id")?;
        check_non_empty(&self.name, "name")?;
        check_positive(self.design_density_mm_min, "design_density_mm_min")?;
        check_positive(self.remote_area_m2, "remote_area_m2")?;
        check_positive(self.max_coverage_per_head_m2, "max_coverage_per_head_m2")?;
        check_non_negative(
            self.min_operating_pressure_bar,
            "min_operating_pressure_bar",
        )?;
        check_non_negative(
            self.hose_stream_allowance_l_min,
            "hose_stream_allowance_l_min",
        )?;
        check_positive(self.duration_min, "duration_min")?;
        Ok(())
    }

    /// Computes required flow rate (`L/min`) for a sprinkler covering `coverage_area_m2` (`m^2`).
    ///
    /// Uses `1 mm/min * 1 m^2 = 1 L/min`.
    pub fn required_flow_l_min(&self, coverage_area_m2: f64) -> Result<f64> {
        self.validate()?;
        check_positive(coverage_area_m2, "coverage_area_m2")?;
        Ok(self.design_density_mm_min * coverage_area_m2)
    }

    /// Computes nominal remote-area water storage volume in `m^3` over `duration_min`.
    pub fn nominal_storage_volume_m3(&self) -> Result<f64> {
        self.validate()?;
        let sprinkler_l_min = self.design_density_mm_min * self.remote_area_m2;
        let total_l_min = sprinkler_l_min + self.hose_stream_allowance_l_min;
        Ok(total_l_min * self.duration_min / 1_000.0)
    }
}

/// Collection of config-driven fire hazard specifications loaded from JSON without hardcoded
/// country or jurisdiction enums.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HazardPack {
    /// Unique identifier for this hazard pack.
    pub id: String,
    /// Human-readable pack title.
    pub name: String,
    /// Hazard classification entries defined by this pack.
    pub classes: Vec<HazardClassSpec>,
}

impl HazardPack {
    /// Loads the bundled reference NFPA 13 and EN 12845 style hazard pack from JSON.
    pub fn builtin_reference() -> Result<Self> {
        Self::from_json_str(REFERENCE_HAZARDS_JSON)
    }

    /// Parses and checks a [`HazardPack`] from a JSON string.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let pack: Self = serde_json::from_str(json)?;
        pack.validate()?;
        Ok(pack)
    }

    /// Checks and serializes this [`HazardPack`] to a JSON string.
    pub fn to_json_string(&self) -> Result<String> {
        self.validate()?;
        Ok(serde_json::to_string(self)?)
    }

    /// Checks pack metadata, non-empty class list, unique class identifiers, and all class specs.
    pub fn validate(&self) -> Result<()> {
        check_non_empty(&self.id, "id")?;
        check_non_empty(&self.name, "name")?;
        if self.classes.is_empty() {
            return Err(FireError::InvalidInput(
                "hazard pack must contain at least one hazard class".to_string(),
            ));
        }
        let mut seen = HashSet::with_capacity(self.classes.len());
        for spec in &self.classes {
            spec.validate()?;
            if !seen.insert(spec.id.as_str()) {
                return Err(FireError::InvalidInput(format!(
                    "duplicate hazard class id: {}",
                    spec.id
                )));
            }
        }
        Ok(())
    }

    /// Looks up a hazard class by identifier, returning `None` if absent.
    #[must_use]
    pub fn class(&self, id: &str) -> Option<&HazardClassSpec> {
        self.classes.iter().find(|spec| spec.id == id)
    }

    /// Looks up a hazard class by identifier or returns [`FireError::InvalidInput`].
    pub fn require_class(&self, id: &str) -> Result<&HazardClassSpec> {
        self.class(id).ok_or_else(|| {
            FireError::InvalidInput(format!(
                "hazard class '{id}' not found in pack '{}'",
                self.id
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{HazardClassSpec, HazardPack};
    use crate::error::{FireError, Result};

    #[test]
    fn hazard_pack_builtin_reference_and_json_roundtrip() -> Result<()> {
        let pack = HazardPack::builtin_reference()?;
        pack.validate()?;
        assert_eq!(pack.id, "fire-hazards-reference");

        let lh = pack.require_class("light_hazard")?;
        assert!((lh.design_density_mm_min - 4.1).abs() < 1.0e-12);
        assert!((lh.remote_area_m2 - 139.0).abs() < 1.0e-12);
        assert!((lh.min_operating_pressure_bar - 0.5).abs() < 1.0e-12);
        assert!((lh.required_flow_l_min(12.0)? - 49.2).abs() < 1.0e-12);

        let oh1 = pack.require_class("ordinary_hazard_1")?;
        assert!((oh1.design_density_mm_min - 6.1).abs() < 1.0e-12);

        let oh2 = pack.require_class("ordinary_hazard_2")?;
        assert!((oh2.design_density_mm_min - 8.1).abs() < 1.0e-12);

        let eh1 = pack.require_class("extra_hazard_1")?;
        assert!((eh1.design_density_mm_min - 12.2).abs() < 1.0e-12);
        assert!(eh1.nominal_storage_volume_m3()? > 400.0);

        let en_oh1 = pack.require_class("en_oh1")?;
        assert!((en_oh1.design_density_mm_min - 5.0).abs() < 1.0e-12);

        let json = pack.to_json_string()?;
        let decoded = HazardPack::from_json_str(&json)?;
        assert_eq!(decoded, pack);
        Ok(())
    }

    #[test]
    fn hazard_pack_rejects_invalid_json_duplicates_and_bounds() -> Result<()> {
        assert!(matches!(
            HazardPack::from_json_str("{invalid json"),
            Err(FireError::Json(_))
        ));

        let base = HazardPack::builtin_reference()?;
        assert!(matches!(
            base.require_class("nonexistent"),
            Err(FireError::InvalidInput(_))
        ));

        let mut empty = base.clone();
        empty.classes.clear();
        assert!(matches!(empty.validate(), Err(FireError::InvalidInput(_))));

        let mut dup = base.clone();
        let first = dup
            .classes
            .first()
            .cloned()
            .ok_or_else(|| FireError::InvalidInput("missing base class".to_string()))?;
        dup.classes.push(first);
        assert!(matches!(dup.validate(), Err(FireError::InvalidInput(_))));

        let mut bad_density = HazardClassSpec {
            id: "bad".to_string(),
            name: "Bad".to_string(),
            design_density_mm_min: 0.0,
            remote_area_m2: 100.0,
            max_coverage_per_head_m2: 12.0,
            min_operating_pressure_bar: 0.5,
            hose_stream_allowance_l_min: 0.0,
            duration_min: 30.0,
        };
        assert!(matches!(
            bad_density.validate(),
            Err(FireError::InvalidInput(_))
        ));

        bad_density.design_density_mm_min = 5.0;
        bad_density.min_operating_pressure_bar = -0.1;
        assert!(matches!(
            bad_density.validate(),
            Err(FireError::InvalidInput(_))
        ));
        Ok(())
    }
}
