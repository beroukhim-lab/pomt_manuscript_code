import sys 
import os 
import pandas as pd 
import numpy as np
import biolib
from Bio import Entrez, SeqIO
import matplotlib.pyplot as plt 
import seaborn as sns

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
    """Plots the topology data and saves it to a PDF."""
    fig, axs = plt.subplots(nrows=5, ncols=1, figsize=(10, 12), sharex=True)

    sns.lineplot(data=topology_df, x=topology_df.index, y="signal_peptide", color="blue", ax=axs[0])
    axs[0].set_title('Signal Peptide')

    sns.lineplot(data=topology_df, x=topology_df.index, y="extracellular", color="black", ax=axs[1])
    axs[1].set_title('Extracellular')

    sns.lineplot(data=topology_df, x=topology_df.index, y="membrane", color="red", ax=axs[2])
    axs[2].set_title('Membrane')

    sns.lineplot(data=topology_df, x=topology_df.index, y="intracellular", color="orange", ax=axs[3])
    axs[3].set_title('Intracellular')

    sns.lineplot(data=topology_df, x=topology_df.index, y="hydro", color="pink", ax=axs[4])
    axs[4].set_title('Hydrophobicity')

    plt.xlabel('Residue Index')
    
    for ax in axs:
        ax.set_ylabel('Probability / Score')

    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.rcParams['pdf.fonttype'] = 42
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
