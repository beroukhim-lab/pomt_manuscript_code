import sys 
import os 
import pandas as pd 
import numpy as np
import biolib
from Bio import Entrez, SeqIO
import matplotlib.pyplot as plt 
import seaborn as sns

plt.rcParams["font.family"] = "Arial"
plt.rcParams["pdf.fonttype"] = 42

#Input KIAA Sequence
KIAA1549_SEQUENCE = "MPGARRRRRGAAMEGKPRAGVALAPGPSGRRPSARCARRRRPGLLLPGLWLLLLARPASCAPDELSPEQH\nNLSLYSMELVLKKSTGHSAAQVALTETAPGSQHSSPLHVTAPPSATTFDTAFFNQGKQTKSTADPSIFVA\nTYVSVTSKEVAVNDDEMDNFLPDTHWTTPRMVSPIQYITVSPPGLPREALEPMLTPSLPMVSLQDEEVTS\nGWQNTTRQPAAYAESASHFHTFRSAFRTSEGIVPTPGRNLVLYPTDAYSHLSSRTLPEIVASLTEGVETT\nLFLSSRSLMPQPLGDGITIPLPSLGEVSQPPEEVWATSADRYTDVTTVLSQSLEETISPRTYPTVTASHA\nALAFSRTHSPLLSTPLAFASSASPTDVSSNPFLPSDSSKTSELHSNSALPGPVDNTHILSPVSSFRPYTW\nCAACTVPSPQQVLATSLMEKDVGSGDGAETLCMTVLEESSISLMSSVVADFSEFEEDPQVFNTLFPSRPI\nVPLSSRSMEISETSVGISAEVDMSSVTTTQVPPAHGRLSVPASLDPTAGSLSVAETQVTPSSVTTAFFSV\nITSILLDSSFSVIANKNTPSLAVRDPSVFTPYSLVPSVESSLFSDQERSSFSEHKPRGALDFASSFFSTP\nPLELSGSISSPSEAPASLSLMPSDLSPFTSQSFSPLVETFTLFDSSDLQSSQLSLPSSTNLEFSQLQPSS\nELPLNTIMLLPSRSEVSPWSSFPSDSLEFVEASTVSLTDSEAHFTSAFIETTSYLESSLISHESAVTALV\nPPGSESFDILTAGIQATSPLTTVHTTPILTESSLFSTLTPPDDQISALDGHVSVLASFSKAIPTGTVLIT\nDAYLPSGSSFVSEATPFPLPTELTVVGPSLTPTEVPLNTSTEVSTTSTGAATGGPLDSTLMGDAASQSPP\nESSAAPPLPSLRPVTAFTLEATVDTPTLATAKPPYVCDITVPDAYLITTVLARRAVQEYIITAIKEVLRI\nHFNRAVELKVYELFTDFTFLVTSGPFVYTAISVINVLINSKLVRDQTPLILSVKPSFLVPESRFQVQTVL\nQFVPPSVDTGFCNFTQRIEKGLMTALFEVRKHHQGTYNLTVQILNITISSSRVTPRRGPVNIIFAVKSTQ\nGFLNGSEVSELLRNLSVVEFSFYLGYPVLQIAEPFQYPQLNLSQLLKSSWVRTVLLGVMEKQLQNEVFQA\nEMERKLAQLLSEVSTRRRMWRRATVAAGNSVVQVVNVSRLEGDDNPVQLIYFVEDQDGERLSAVKSSDLI\nNKMDLQRAAIILGYRIQGVIAQPVDRVKRPSPESQSNNLWVIVGVVIPVLVVMVIVVILYWKLCRTDKLD\nFQPDTVANIQQRQKLQIPSVKGFDFAKQHLGQHNKDDILIIHEPAPLPGPLKDHTTPSENGDVPSPKSKI\nPSKNVRHRGRVSPSDADSTVSEESSERDAGDKTPGAVNDGRSHRAPQSGPPLPSSGNEQHSSASIFEHVD\nRISRPPEASRRVPSKIQLIAMQPIPAPPVQRPSPADRVAESNKINKEIQTALRHKSEIEHHRNKIRLRAK\nRRGHYEFPVVDDLSSGDTKERHRVYRRAQMQIDKILDPTASVPSVFIEPRKSSRIKRSPKPRRKHQVNGC\nPADAEKDRLITTDSDGTYRRPPGVHNSAYIGCPSDPDLPADVQTPSSVELGRYPALPFPASQYIPPQPSI\nEEARQTMHSLLDDAFALVAPSSQPASTAGVGPGVPPGLPANSTPSQEERRATQWGSFYSPAQTANNPCSR\nYEDYGMTPPTGPLPRPGFGPGLLQSTELVPPDPQQPQASAEAPFAARGIYSEEMPSVARPRPVGGTTGSQ\nIQHLTQVGIASRIGAQPVEIPPSRGSQYGGPGWPSYGEDEAGRREATHMLGHQEYSSSPLFQVPRTSGRE\nPSAPSGNLPHRGLQGPGLGYPTSSTEDLQPGHSSASLIKAIREELLRLSQKQSTVQNFHS"




def compute_hydro(seq: str) -> np.ndarray:
    """Computes the hydrophobicity of a sequence using a moving average."""
    def moving_avg(x, n):
        cumsum = np.cumsum(np.insert(x, 0, 0)) 
        return (cumsum[n:] - cumsum[:-n]) / float(n)

    ws = 19 #window size

    #Kyte & Doolittle hydrophobicity values
    kd = { 'A': 1.8,'R':-4.5,'N':-3.5,'D':-3.5,'C': 
    2.5,'Q':-3.5,'E':-3.5,'G':-0.4,'H':-3.2,'I': 
    4.5,'L': 3.8,'K':-3.9,'M': 1.9,'F': 2.8,'P':-1.6,
    'S':-0.8,'T':-0.7,'W':-0.9,'Y':-1.3,'V': 4.2 }

    values = [kd[residue] for residue in seq]
    median_val = np.median(values)

    #Pad with median values for the moving average window
    padded_values = np.pad(values, (ws // 2, ws // 2), 'constant', constant_values=median_val)
    hydro_values = moving_avg(padded_values, ws)
    
    return hydro_values




def load_process_topology(topology_csv_path: str, hydro_values: np.ndarray) -> pd.DataFrame:
    """Loads and processes the DeepTMHMM topology data."""
    topology_data = []
    with open(topology_csv_path) as file:
        for line in file:
            if line.startswith("#"):
                continue
            else:
                splitline = line.strip().split(",")
                residue = splitline[0].split(" ")[1]
                pred_membrane = splitline[3]
                pred_intracellular = splitline[4]
                pred_extracellular = splitline[5]
                pred_signal_peptide = splitline[6]
                data_dict = {
                    "residue": residue,
                    "intracellular": pred_intracellular,
                    "extracellular": pred_extracellular,
                    "membrane": pred_membrane,
                    "signal_peptide": pred_signal_peptide    
                }   
                topology_data.append(data_dict)

    topology_df = pd.DataFrame(topology_data)
    
    if len(topology_df) != len(hydro_values):
        raise ValueError(f"Mismatch in length between topology data ({len(topology_df)}) and hydrophobicity values ({len(hydro_values)}).")

    topology_df['hydro'] = hydro_values
    columns_to_float = ['intracellular', 'extracellular', 'membrane', 'signal_peptide', 'hydro']
    for column in columns_to_float:
        topology_df[column] = topology_df[column].astype(float)
    return topology_df




def write_topology(topology_df: pd.DataFrame, output_path: str) -> None:
    """Writes the topology data to a CSV file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    topology_df.to_csv(output_path, sep = ",", index=False)




def check_seq(topology_df: pd.DataFrame, seq: str) -> bool:
    """Checks if the sequence from the topology data matches the provided sequence."""
    topology_seq = "".join(topology_df['residue'])
    return topology_seq == seq




def plot_hydro_tmhmm(topology_df: pd.DataFrame, output_path: str) -> None:
    """Plot hydrophobicity with a compact topology map overlaid at the top."""
    topology_columns = ['signal_peptide', 'extracellular', 'membrane', 'intracellular']
    topology_labels = {
        'signal_peptide': 'Signal peptide',
        'extracellular': 'Extracellular',
        'membrane': 'Membrane',
        'intracellular': 'Intracellular'
    }
    topology_colors = {
        'signal_peptide': '#00FF66',
        'extracellular': '#FF00FF',
        'membrane': '#FFFF00',
        'intracellular': '#00E5FF'
    }

    plot_df = topology_df.copy()
    plot_df['residue_index'] = np.arange(1, len(plot_df) + 1)
    plot_df['topology_state'] = plot_df[topology_columns].idxmax(axis=1)

    fig, ax = plt.subplots(figsize=(14, 5.5))

    sns.lineplot(
        data=plot_df,
        x='residue_index',
        y='hydro',
        color='#FF5A00',
        linewidth=2.2,
        ax=ax
    )
    ax.set_title('KIAA1549 Hydrophobicity with DeepTMHMM Topology Map', fontsize=14, pad=16)
    ax.set_xlabel('Residue Index')
    ax.set_ylabel('Kyte-Doolittle hydrophobicity')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    y_bottom, y_top = 0.94, 0.995
    state_groups = plot_df['topology_state'].ne(plot_df['topology_state'].shift()).cumsum()

    for _, segment_df in plot_df.groupby(state_groups, sort=False):
        state = segment_df['topology_state'].iloc[0]
        segment_start = segment_df['residue_index'].iloc[0] - 0.5
        segment_end = segment_df['residue_index'].iloc[-1] + 0.5
        segment_width = segment_end - segment_start

        ax.axvspan(
            segment_start,
            segment_end,
            ymin=y_bottom,
            ymax=y_top,
            facecolor=topology_colors[state],
            edgecolor='white',
            linewidth=0.8,
            alpha=0.95
        )
        if segment_width >= 40:
            ax.text(
                segment_start + (segment_width / 2),
                (y_bottom + y_top) / 2,
                topology_labels[state],
                transform=ax.get_xaxis_transform(),
                ha='center',
                va='center',
                fontsize=8,
                color='black'
            )

    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=600, bbox_inches='tight')
    plt.show()




def main():
    """Main function to run the analysis."""
    
    #Clean the sequence once to remove any whitespace/newlines
    cleaned_sequence = "".join(KIAA1549_SEQUENCE.split())

    script_dir = os.path.dirname(os.path.realpath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, '..'))

    input_dir = os.path.join(project_root, 'input_data')
    output_dir = os.path.join(project_root, 'output')

    topology_csv_path = os.path.join(input_dir, "KIAA1549_probs.csv")
    output_csv_path = os.path.join(output_dir, "topology_for_supplement.csv")
    output_pdf_path = os.path.join(output_dir, "topology_analysis.pdf")
    
    hydro_values = compute_hydro(cleaned_sequence)
    
    try:
        topology_df = load_process_topology(topology_csv_path, hydro_values)
    except FileNotFoundError:
        print(f"Error: Input file not found at {topology_csv_path}", file=sys.stderr)
        print("Please ensure the input file exists in the 'input' directory relative to the project root.", file=sys.stderr)
        sys.exit(1)
    except ValueError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)

    print("Topology data loaded and processed:")
    print(topology_df.head())
    
    if check_seq(topology_df, cleaned_sequence):
        print("Sequence check passed: The sequence from topology data matches the reference sequence.")
    else:
        print("Warning: Sequence check failed. The sequences do not match.", file=sys.stderr)

    write_topology(topology_df, output_csv_path)
    print(f"Topology data written to {output_csv_path}")

    plot_hydro_tmhmm(topology_df, output_pdf_path)
    print(f"Plot saved to {output_pdf_path}")


if __name__ == "__main__":
    main()
