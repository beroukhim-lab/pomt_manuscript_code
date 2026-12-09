import os 
import sys
import pandas as pd 
import numpy as np 
import seaborn as sns 
import matplotlib.pyplot as plt
import argparse

plt.rcParams["font.family"] = "Arial"
plt.rcParams["pdf.fonttype"] = 42


#parse arguments
def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depmap_data", help="input depmap crispr dependency scores")
    parser.add_argument("--output_path", help="path for output file")
    args = parser.parse_args()
    return args


#define a function to load the depmap data
def load_depmap_data(args):
    depmap_data = pd.read_csv(args.depmap_data, sep=",")
    depmap_data.columns = depmap_data.columns.map(lambda x: x.split()[0])
    depmap_data = depmap_data.rename(columns={"Unnamed:": "sample"})

    keep_cols = ["sample", "POMT1", "POMT2", "DPM1", "DPM2", "DPM3"]
    filtered_depmap_data = depmap_data[keep_cols].copy()

    return filtered_depmap_data



#Define a function to plot the plot
def plot_histogram(args, filtered_depmap_data):
    melted = filtered_depmap_data.melt(id_vars="sample", var_name="gene", value_name="effect")

    plt.figure(figsize=(3, 3))
    sns.stripplot(data=melted, x="gene", y="effect", jitter=0.25, size=3, alpha=0.4, color="steelblue")
    sns.boxplot(data=melted, x="gene", y="effect", showcaps=False, boxprops={"facecolor": "none"},
                whiskerprops={"linewidth": 0}, medianprops={"color": "red", "linewidth": 1}, showfliers=False)
    plt.xlabel("gene")
    plt.ylabel("Chronos score")
    plt.title("DepMap gene dependency scores")
    plt.grid(False)
    plt.axhline(y=0, color="gray", linestyle="--", linewidth=1)
    plt.axhline(y=-1, color="gray", linestyle="--", linewidth=1)

    out_path = args.output_path if args.output_path.endswith(".pdf") else args.output_path + ".pdf"
    plt.tight_layout()
    plt.savefig(out_path, dpi=600, bbox_inches="tight")



#define the main function
def main():
    args = parse_arguments()
    filtered_depmap_data = load_depmap_data(args)
    plot_histogram(args, filtered_depmap_data)


#do the thing
if __name__ == "__main__":
    main()




    
