from __future__ import annotations

import argparse
import json
from pathlib import Path

from .core import calculate_loop, write_points_csv
from .plotting import plot_loop_summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Calculate PFM hysteresis and SHO features from Asylum Research CSV files.")
    parser.add_argument("input_csv", type=Path, help="Raw loop CSV exported from Igor/Asylum Research")
    parser.add_argument("--out-dir", type=Path, default=Path("results"), help="Output directory")
    parser.add_argument("--prefix", default=None, help="Output filename prefix")
    args = parser.parse_args()

    result = calculate_loop(args.input_csv)
    prefix = args.prefix or args.input_csv.stem
    args.out_dir.mkdir(parents=True, exist_ok=True)

    points_csv = args.out_dir / f"{prefix}_points.csv"
    features_json = args.out_dir / f"{prefix}_features.json"
    preview_png = args.out_dir / f"{prefix}_preview.png"

    write_points_csv(result.points, points_csv)
    features_json.write_text(json.dumps(result.features, indent=2, ensure_ascii=False), encoding="utf-8")
    plot_loop_summary(result.points, preview_png, title=f"PFM loop summary: {args.input_csv.name}", features=result.features)

    print(f"points={points_csv}")
    print(f"features={features_json}")
    print(f"preview={preview_png}")


if __name__ == "__main__":
    main()
