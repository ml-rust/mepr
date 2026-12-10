# Changelog

All notable changes to `mepr` are documented in this file.

Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).
`mepr` uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.3.1] - 2026-12-10

### Added

- `plumbing`: Domestic water pipe trees are sized from IPC or EN 806-3 fixture units, with solved node pressures and limit violations reported. Pass your own demand table to replace the built-in curves.

## [0.3.0] - 2026-12-09

### Added

- `mepr-core`: add EnergyPlus EPW and NREL TMY3 8760-hour weather parsers (`weather`: `parse_epw`, `parse_tmy3`, `WeatherYear`).
- `mepr-thermal`: add ISO 52016-1 multi-node RC annual thermal solver with ASHRAE 140 / BESTEST Case 600 and Case 900 verification (`iso52016`), plus Perez-sky `sDA 300/50%` and `ASE 1000,250` daylight autonomy (`daylight`).
- `mepr-acoustics`: add ISO 3382-1/2 octave-band (`125 Hz..=4 kHz`) Sabine, Eyring-Norris, and Fitzroy `RT60`, `EDT`, `C80`, critical distance, and IEC 60268-16 `STI` room acoustics crate re-exported as `mepr::acoustics`.

## [0.2.0] - 2026-12-05

### Added

- `mepr-fluid::duct`: add supply duct tree sizing (`size_duct_tree`), standard 25 mm / 50 mm sheet-metal rounding (`DuctShape::round_up_to_increment`), Reynolds and friction-factor reporting on sizing outputs, and top-level `mepr::duct` re-export.
- `benchmarks`: add worked analytical parity benchmarks for EPANET 2.2 3-reservoir and looped pipe networks, ASHRAE Fundamentals Ch. 21 duct sizing, and ASHRAE Standard 140 steady-state envelope and solar energy balance.

## [0.1.0] - 2026-12-04

### Added

- `workspace`: initial pure-Rust MEP engineering library (`mepr-core`, `mepr-thermal`, `mepr-fluid`, `mepr-fire`) with ASHRAE psychrometrics, RTS cooling and heating loads, OTTV/RTTV checks, Todini-Pilati GGA pipe networks on `numr`, equal-friction and static-regain duct sizing, and NFPA 13 fire sprinkler hydraulics.

[Unreleased]: https://github.com/ml-rust/mepr/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/ml-rust/mepr/releases/tag/v0.2.0
