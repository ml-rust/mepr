# Changelog

## 0.2.0

- `mepr-fluid::duct`: add supply duct tree sizing (`size_duct_tree`), standard 25 mm / 50 mm sheet-metal rounding (`DuctShape::round_up_to_increment`), Reynolds and friction-factor reporting on sizing outputs, and top-level `mepr::duct` re-export.
- `benchmarks`: add worked analytical parity benchmarks for EPANET 2.2 3-reservoir and looped pipe networks, ASHRAE Fundamentals Ch. 21 duct sizing, and ASHRAE Standard 140 steady-state envelope and solar energy balance.

## 0.1.0

- `workspace`: initial pure-Rust MEP engineering library (`mepr-core`, `mepr-thermal`, `mepr-fluid`, `mepr-fire`) with ASHRAE psychrometrics, RTS cooling and heating loads, OTTV/RTTV checks, Todini-Pilati GGA pipe networks on `numr`, equal-friction and static-regain duct sizing, and NFPA 13 fire sprinkler hydraulics.
