from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


# Settings
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIRECTORY = PROJECT_ROOT / "examples" / "output" / "h6_ring_magnetic_field"
INPUT_DIRECTORY = RESULTS_DIRECTORY / "random_phase_test" / "trotter" / "points"
OUTPUT_FILE = RESULTS_DIRECTORY / "h6_ring_random_phase_test_trotter_statistics.csv"


def statistics(values: NDArray[np.float64]) -> dict[str, float]:
    p16, p84 = np.quantile(values, [0.16, 0.84])
    return {
        "median": float(np.median(values)),
        "p16": float(p16),
        "p84": float(p84),
        "minimum": float(np.min(values)),
        "maximum": float(np.max(values)),
    }


def main() -> int:
    paths = sorted(INPUT_DIRECTORY.glob("point_*.npz"))
    if not paths:
        raise FileNotFoundError(f"No point_*.npz files found in {INPUT_DIRECTORY}")

    rows = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            energies = data["energies"]
            theta_column = data["observable_names"].tolist().index(
                "kinetic_orbital_angular_momentum_theta"
            )
            angular = data["observable_values"][:, theta_column]
            row = {
                "theta_degrees": float(data["theta_degrees"]),
                "num_samples": int(energies.size),
            }
            for name, values in (("energy_ha", energies), ("kin_ang_mo_hbar", angular)):
                row.update({f"{name}_{key}": value for key, value in statistics(values).items()})
            rows.append(row)

    rows.sort(key=lambda row: row["theta_degrees"])
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_FILE.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved statistics for {len(rows)} angles to {OUTPUT_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
