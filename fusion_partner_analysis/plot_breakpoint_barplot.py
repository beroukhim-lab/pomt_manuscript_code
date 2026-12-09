import argparse
import os
import tempfile
from collections import Counter

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "matplotlib"))
os.environ.setdefault("XDG_CACHE_HOME", tempfile.gettempdir())

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

plt.rcParams["font.family"] = "Arial"
plt.rcParams["pdf.fonttype"] = 42


# These coordinates match the hg19 exon intervals used in the notebook.
BRAF_EXON_COORDS = {
    "exon 1": (140624366, 140624503),
    "exon 2": (140549911, 140550012),
    "exon 3": (140534409, 140534672),
    "exon 4": (140508692, 140508795),
    "exon 5": (140507760, 140507862),
    "exon 6": (140501212, 140501360),
    "exon 7": (140500162, 140500281),
    "exon 8": (140494108, 140494267),
    "exon 9": (140487348, 140487384),
    "exon 10": (140485489, 140485608),
    "exon 11": (140482821, 140482957),
    "exon 12": (140481376, 140481493),
    "exon 13": (140477791, 140477875),
    "exon 14": (140476712, 140476888),
    "exon 15": (140453987, 140454033),
    "exon 16": (140453075, 140453193),
    "exon 17": (140449087, 140449218),
    "exon 18": (140439612, 140439746),
    "exon 19": (140434397, 140434570),
}


def parse_arguments():
    parser = argparse.ArgumentParser()

    script_dir = os.path.dirname(os.path.realpath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))

    parser.add_argument(
        "--adult_fusions",
        required=True,
        help="Path to the adult FGDB fusion TSV used in the notebook.",
    )
    parser.add_argument(
        "--ped_fusions",
        required=True,
        help="Path to the pediatric Lorena fusion Excel workbook used in the notebook.",
    )
    parser.add_argument(
        "--ped_sheet_name",
        default="All_Fusions",
        help="Worksheet name in the pediatric fusion workbook.",
    )
    parser.add_argument(
        "--output_path",
        default=os.path.join(project_root, "output", "ped_breakpoint_frequency.pdf"),
        help="Path for the output breakpoint barplot PDF.",
    )
    parser.add_argument(
        "--count_output_path",
        default=os.path.join(project_root, "output", "braf_breakpoint_count.tsv"),
        help="Path for the merged breakpoint count table.",
    )

    return parser.parse_args()


def ensure_parent_dir(path: str) -> None:
    parent_dir = os.path.dirname(path)
    if parent_dir:
        os.makedirs(parent_dir, exist_ok=True)


def normalize_plot_output_path(output_path: str) -> str:
    return output_path if output_path.endswith(".pdf") else output_path + ".pdf"


def normalize_table_output_path(output_path: str) -> str:
    return output_path if os.path.splitext(output_path)[1] else output_path + ".tsv"


def load_adult_fusions(adult_fusions_path: str) -> pd.DataFrame:
    adult_fusion_partners = pd.read_csv(
        adult_fusions_path,
        sep="\t",
        header=None,
        usecols=[7, 9, 11, 13],
        low_memory=False,
    )
    adult_fusion_partners.rename(
        columns={
            7: "gene1",
            9: "gene1_exon_start_pos",
            11: "gene2",
            13: "gene2_exon_start_pos",
        },
        inplace=True,
    )
    adult_fusion_partners["gene1_exon_start_pos"] = pd.to_numeric(
        adult_fusion_partners["gene1_exon_start_pos"],
        errors="coerce",
    )
    adult_fusion_partners["gene2_exon_start_pos"] = pd.to_numeric(
        adult_fusion_partners["gene2_exon_start_pos"],
        errors="coerce",
    )
    return adult_fusion_partners


def load_pediatric_fusions(ped_fusions_path: str, ped_sheet_name: str) -> pd.DataFrame:
    return pd.read_excel(
        ped_fusions_path,
        sheet_name=ped_sheet_name,
        usecols=["Gene 1", "Gene 2", "Gene 1 Breakpoint", "Gene 2 Breakpoint"],
    )


def get_ped_breakpoints(lorena_fusion_partners: pd.DataFrame) -> pd.DataFrame:
    ped_breakpoint_df = lorena_fusion_partners.copy()
    ped_breakpoint_df = ped_breakpoint_df[
        (ped_breakpoint_df["Gene 1"] == "BRAF") | (ped_breakpoint_df["Gene 2"] == "BRAF")
    ].copy()
    gene1_breakpoint = ped_breakpoint_df["Gene 1 Breakpoint"].fillna("")
    gene2_breakpoint = ped_breakpoint_df["Gene 2 Breakpoint"].fillna("")
    ped_breakpoint_df = ped_breakpoint_df[
        gene1_breakpoint.str.contains("exon", na=False)
        & gene2_breakpoint.str.contains("exon", na=False)
        & (~gene1_breakpoint.str.contains("/", na=False))
        & (~gene2_breakpoint.str.contains("/", na=False))
    ].copy()
    ped_breakpoint_df.drop_duplicates(inplace=True)
    ped_breakpoint_df["braf_breakpoint"] = np.where(
        ped_breakpoint_df["Gene 1"] == "BRAF",
        ped_breakpoint_df["Gene 1 Breakpoint"],
        ped_breakpoint_df["Gene 2 Breakpoint"],
    )
    return ped_breakpoint_df


def get_adult_breakpoints(adult_fusion_partners: pd.DataFrame) -> pd.DataFrame:
    adult_breakpoint_df = adult_fusion_partners[
        (adult_fusion_partners["gene1"] == "BRAF") | (adult_fusion_partners["gene2"] == "BRAF")
    ].copy()
    adult_breakpoint_df.drop_duplicates(inplace=True)
    adult_breakpoint_df["braf_exon_start"] = np.where(
        adult_breakpoint_df["gene1"] == "BRAF",
        adult_breakpoint_df["gene1_exon_start_pos"],
        adult_breakpoint_df["gene2_exon_start_pos"],
    )

    exon_list = []
    for _, row in adult_breakpoint_df.iterrows():
        braf_exon_start = row["braf_exon_start"]
        found_exon = False

        for exon_name, (exon_start, exon_end) in BRAF_EXON_COORDS.items():
            exon_min = exon_start - 2
            exon_max = exon_end + 2
            if exon_min <= braf_exon_start <= exon_max:
                exon_list.append(exon_name)
                found_exon = True
                break

        if not found_exon:
            exon_list.append("no_exon_found")

    adult_breakpoint_df["braf_breakpoint"] = exon_list
    return adult_breakpoint_df


def compute_num_fusions_per_exon_breakpoint(
    ped_breakpoint_df: pd.DataFrame,
    adult_breakpoint_df: pd.DataFrame,
) -> pd.DataFrame:
    adult_breakpoint_count_df = pd.DataFrame(
        Counter(adult_breakpoint_df["braf_breakpoint"]).items(),
        columns=["braf_breakpoint", "adult_count"],
    )
    ped_breakpoint_count_df = pd.DataFrame(
        Counter(ped_breakpoint_df["braf_breakpoint"]).items(),
        columns=["braf_breakpoint", "ped_count"],
    )

    # Preserve the exon ordering from the notebook plot.
    merged_df = pd.DataFrame({"braf_breakpoint": [f"exon {i}" for i in range(1, 19)]})
    merged_df = pd.merge(merged_df, adult_breakpoint_count_df, on="braf_breakpoint", how="left")
    merged_df = pd.merge(merged_df, ped_breakpoint_count_df, on="braf_breakpoint", how="left")
    merged_df = merged_df.fillna(0)
    merged_df["adult_count"] = merged_df["adult_count"].astype(int)
    merged_df["ped_count"] = merged_df["ped_count"].astype(int)

    return merged_df


def write_breakpoint_counts(merged_df: pd.DataFrame, count_output_path: str) -> None:
    ensure_parent_dir(count_output_path)
    merged_df.to_csv(count_output_path, sep="\t", index=False)


def plot_breakpoint_barplot(merged_df: pd.DataFrame, output_path: str) -> None:
    ensure_parent_dir(output_path)
    plt.figure()
    sns.barplot(data=merged_df, x="braf_breakpoint", y="ped_count")
    plt.savefig(output_path, dpi=600, bbox_inches="tight")
    plt.close()


def main():
    args = parse_arguments()

    plot_output_path = normalize_plot_output_path(args.output_path)
    count_output_path = normalize_table_output_path(args.count_output_path)

    adult_fusion_partners = load_adult_fusions(args.adult_fusions)
    lorena_fusion_partners = load_pediatric_fusions(args.ped_fusions, args.ped_sheet_name)
    ped_breakpoint_df = get_ped_breakpoints(lorena_fusion_partners)
    adult_breakpoint_df = get_adult_breakpoints(adult_fusion_partners)
    merged_df = compute_num_fusions_per_exon_breakpoint(
        ped_breakpoint_df,
        adult_breakpoint_df,
    )

    write_breakpoint_counts(merged_df, count_output_path)
    plot_breakpoint_barplot(merged_df, plot_output_path)

    print(f"Wrote breakpoint counts to {count_output_path}")
    print(f"Wrote breakpoint plot to {plot_output_path}")


if __name__ == "__main__":
    main()
