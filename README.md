# POMT Manuscript Code Archive
This github repository describes the code and data sources used to generate the figures described in the following manuscript:
https://www.biorxiv.org/content/10.1101/2025.08.18.670743v1




## Data Sources

### RNA-Seq
Bulk RNA-Seq from human pLGG tumors can be accessed through [this: PMID] manuscript
Bulk RNA-Seq from IUE tumor models is deposted at [this: GEO]

### scRNA-Seq
Single cell RNA-Seq data from human pLGG tumors is deposited at [this: GEO]


### DepMap
DepMap 22q4 chronos scores





## Running scripts


### Infer KIAA1549 topology and transmembrane domain
```
python /pomt_manuscript_code/fusion_partner_analysis/infer_kiaa1549_tm_domain.py
```


### Cellprofiler image analysis scripts
Scripts necessary for running cellprofiler to analyze KIAA1549::BRAF localization are in the cell_profiler subdirectory


### Analysis of number of unique fusion species in pediatric and adult tumors



### Analysis of scRNA-Seq data



### Analysis of POLR2B chronos score
'''
python plot_polr2b_chronos.py \
  --depmap_data /path/to/depmap/24q2/chronos/scores \
  --output_path /path/to/output/polr2b_distribution.pdf
'''


### Analaysis of DepMap scores for POMT and DPM complex protein
'''
python plot_pomt_dpm_chronos.py \
  --depmap_data /path/to/depmap/24q2/chronos/scores \
  --output_path /path/to/output/pomt_dpm_distribution.pdf
'''


### Analysis of IUE RNA-Seq


### Analysis of BRAF fusion breakpoints
```
python plot_breakpoint_barplot.py \
  --adult_fusions /path/to/combinedFGDB2genes_ORF_analyzed_gencode_h19v19_real_Inframe_only_transcript_seq_with_orffinder_result.txt \
  --ped_fusions /path/to/lorena_fusion_partners.xlsx \
  --output_path /path/to/output/ped_breakpoint_frequency.pdf
```


### Predicting myristoylation motif or transmembrane domain


### Analysis of screen results


### LBT264 RNA-Seq Analysis


### LBT264 Genomics analysis
