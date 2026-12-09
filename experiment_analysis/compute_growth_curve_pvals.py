import sys
import pandas as pd
import numpy as np
import argparse
from pathlib import Path
from scipy.integrate import simpson
from numpy import trapz
from typing import List


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Compute AUCs from growth curve files (already normalized) across a directory."
    )
    parser.add_argument("--input_dir", required=True, help="Directory containing growth curve files")
    parser.add_argument("--output", required=True, help="Output TSV with raw AUCs")
    parser.add_argument(
        "--time_column",
        default="Time",
        help="Name of the time column in each file (defaults to first column if missing)",
    )
    parser.add_argument(
        "--ignore_substrings",
        nargs="*",
        default=["se", "stderr", "std_error", "std error", "std err"],
        help="Column substrings to ignore (e.g., standard error columns)",
    )
    parser.add_argument(
        "--method",
        default="simpson",
        choices=["simpson", "trapz"],
        help="Numerical integration method for AUC (no normalization applied).",
    )
    parser.add_argument(
        "--normalize_to_sample",
        default=None,
        help="Optional sample name to normalize AUCs within each file (this sample's AUC becomes 1.0).",
    )
    return parser.parse_args()


def _read_table(path: Path, time_column: str) -> pd.DataFrame:
    if path.suffix == ".xlsx":
        return pd.read_excel(path, engine="openpyxl")
    if path.suffix == ".csv":
        return pd.read_csv(path, sep=",", on_bad_lines="skip", engine="python")
    if path.suffix in (".tsv", ".txt"):
        header_line = 0
        with path.open("r") as fh:
            for idx, line in enumerate(fh):
                if time_column in line:
                    header_line = idx
                    break
        try:
            return pd.read_csv(
                path,
                sep="\t",
                on_bad_lines="skip",
                engine="python",
                skiprows=header_line,
                header=0,
            )
        except Exception:
            return pd.read_csv(path, sep=None, engine="python", on_bad_lines="skip", skiprows=header_line, header=0)
    return pd.read_csv(path, sep=None, engine="python", on_bad_lines="skip")
    raise ValueError(f"Unsupported file type: {path}")


def load_all_files(args) -> pd.DataFrame:
    input_dir = Path(args.input_dir)
    if not input_dir.is_dir():
        sys.exit(f"Error: {input_dir} is not a directory or does not exist.")

    files = sorted(
        [
            p
            for p in input_dir.iterdir()
            if p.suffix.lower() in (".xlsx", ".csv", ".tsv", ".txt")
        ]
    )
    if not files:
        sys.exit("No supported files found in input directory.")

    ignore_subs = [s.lower() for s in args.ignore_substrings]
    records = []

    for path in files:
        df = _read_table(path, args.time_column)
        if df.empty:
            continue

        time_col = args.time_column if args.time_column in df.columns else df.columns[0]
        time_series = pd.to_numeric(df[time_col], errors="coerce")

        value_cols = [
            c
            for c in df.columns
            if c != time_col and not any(sub in c.lower() for sub in ignore_subs)
        ]
        for col in value_cols:
            melted = pd.DataFrame(
                {
                    "file_name": path.name,
                    "sample": col,
                    "time": time_series,
                    "value": pd.to_numeric(df[col], errors="coerce"),
                }
            )
            records.append(melted)

    if not records:
        sys.exit("No usable data columns found after ignoring error columns.")

    combined = pd.concat(records, ignore_index=True)
    combined = combined.dropna(subset=["time", "value"])
    return combined


def helper_compute_auc(value_array, timepoint_array, method="simpson", max_value=None):
    if len(value_array) != len(timepoint_array):
        sys.exit("value_array and timepoint_array must have the same length.")
    if len(value_array) < 2:
        return 0.0

    if method == "simpson":
        area = simpson(value_array, x=timepoint_array)
    elif method == "trapz":
        area = trapz(value_array, x=timepoint_array)
    else:
        sys.exit("Incorrect AUC method supplied. Specify either 'simpson' or 'trapz'")

    return area


def compute_per_sample_auc(long_df: pd.DataFrame, args):
    max_times = long_df.groupby(["file_name", "sample"])["time"].max()
    global_time_cap = max_times.min()
    clipped = long_df[long_df["time"] <= global_time_cap]

    records = []
    for (file_name, sample), group in clipped.groupby(["file_name", "sample"]):
        sorted_group = group.sort_values(by="time")
        value_array = sorted_group["value"].to_numpy()
        timepoint_array = sorted_group["time"].to_numpy()
        area = helper_compute_auc(value_array, timepoint_array, method=args.method)
        records.append(
            {
                "file_name": file_name,
                "sample": sample,
                "auc": area,
                "duration_clipped_to": global_time_cap,
                "n_timepoints": len(sorted_group),
            }
        )

    return pd.DataFrame.from_records(records)


def normalize_auc(area_df: pd.DataFrame, ref_sample: str | None) -> pd.DataFrame:
    """
    Normalize AUCs within each file to the AUC of ref_sample (set to 1.0).
    If ref_sample is missing in a file, leaves auc_norm as NaN for that file's rows.
    """
    area_df = area_df.copy()
    area_df["auc_norm"] = np.nan
    if not ref_sample:
        return area_df

    for fname, sub in area_df.groupby("file_name"):
        ref_rows = sub[sub["sample"] == ref_sample]
        if ref_rows.empty:
            continue
        ref_val = ref_rows["auc"].iloc[0]
        if ref_val == 0 or pd.isna(ref_val):
            continue
        area_df.loc[area_df["file_name"] == fname, "auc_norm"] = (
            area_df.loc[area_df["file_name"] == fname, "auc"] / ref_val
        )

    return area_df


def main():
    args = parse_arguments()
    long_df = load_all_files(args)
    print(f"Loaded combined long-format table with {len(long_df)} rows across {long_df['file_name'].nunique()} files")
    area_df = compute_per_sample_auc(long_df, args)
    area_df = normalize_auc(area_df, args.normalize_to_sample)
    out_path = args.output
    area_df.to_csv(out_path, sep="\t", index=False)
    print(f"Wrote AUC table to {out_path}")
    print(area_df.head())


if __name__ == "__main__":
    main()
