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
    depmap_data = pd.read_csv(args.depmap_data, sep = ",")
    depmap_data.columns = depmap_data.columns.map(lambda x: x.split()[0])
    depmap_data.rename(columns = {'Unnamed: 0':'sample'}, inplace=True)
    return depmap_data


#Define a function to plot the plot
def plot_histogram(args, depmap_data):
    sns.histplot(
        data=depmap_data,
        x='POLR2B',
        bins=100,
        edgecolor=None
    )

    plt.axvline(
        x=-1,
        color='gray',
        linestyle="--",
        linewidth=0.5
    )

    plt.axvline(
        x=0,
        color='gray',
        linestyle='--',
        linewidth=0.5
    )

    plt.xlim(-4,1)


    if args.output_path.endswith(".pdf"):
        out_path = args.output_path
    else:
        out_path = args.output_path + ".pdf"

    plt.savefig(out_path, dpi=600, bbox_inches='tight')



#define the main function
def main():
    args = parse_arguments()
    depmap_data = load_depmap_data(args)
    plot_histogram(args, depmap_data)


#do the thing
if __name__ == "__main__":
    main()




    
