#!/usr/bin/env python3
import argparse
import torch
import pandas as pd
import pickle
import numpy as np
from tqdm import tqdm

from VAEAC import VAEAC  # your VAEAC class
#from train_utils import get_dataloader  # assuming you have this helper
from torch.utils.data import DataLoader
from imputation_networks import get_imputation_networks
from prob_utils import GaussianCategoricalSampler
from train_utils import get_per_patient_iwae
from torch.utils.data import TensorDataset, DataLoader
import torch.nn.functional as F

def extract_logits_for_column(distr_params, one_hot_max_sizes, col_index, min_sigma=1e-4, min_prob=1e-4):
    """
    Extracts raw distribution params (e.g. logits for categorical, mean/sigma for Gaussian)
    for a given column from the flat generative network output.
    """
    cur_distr_col = 0
    for i, size in enumerate(one_hot_max_sizes):
        if size <= 1:
            # Gaussian -> 2 params
            params = distr_params[:, cur_distr_col: cur_distr_col + 2]
            cur_distr_col += 2
        else:
            # categorical -> `size` params (logits)
            params = distr_params[:, cur_distr_col: cur_distr_col + size]
            cur_distr_col += size

        if i == col_index:
            return params  # raw logits for categorical, mean/sigma for Gaussian

    raise IndexError(f"Column {col_index} not found")

def main():
    parser = argparse.ArgumentParser(description="Conditional imputation with trained VAEAC.")
    parser.add_argument("--input_file", type=str, required=True, help="Path to input TSV/CSV file.")
    parser.add_argument("--output_file", type=str, required=True, help="Path to save imputed file.")
    parser.add_argument("--model_file", type=str, required=True, help="Path to saved VAEAC .pt file.")
    parser.add_argument("--metadata_file", type=str, required=True, help="Path to saved metadata .pkl file.")
    parser.add_argument("--mask_columns", type=int, nargs="+", required=True,
                        help="Column indices to mask for conditional imputation.")
    parser.add_argument("--num_imputations", type=int, default=10, help="Number of imputations per sample.")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size for imputation.")
    args = parser.parse_args()

    # ---- Load data ----
    df = pd.read_csv(args.input_file, sep="\t", header=None)
    print(f"Loaded data shape: {df.shape}")

    with open("train_test_split/test_df.tsv") as f:
        num_lines = sum(1 for _ in f)
    print("Lines in file:", num_lines)
    print("Rows loaded:", len(pd.read_csv("train_test_split/test_df.tsv", sep="\t", header=None)))

    # ---- Load metadata ----
    with open(args.metadata_file, "rb") as f:
        meta = pickle.load(f)

    #one_hot_max_sizes = metadata["one_hot_max_sizes"]
    one_hot_max_sizes = meta['one_hot_max_sizes']
    norm_mean = meta['norm_mean']
    norm_std = meta['norm_std']
    batch_size = meta['batch_size']
    vlb_scale_factor = meta['vlb_scale_factor']

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_np = df.values.astype(np.float32)
    data = (data_np - norm_mean.numpy()[None]) / norm_std.numpy()[None]
    data = torch.tensor(data, dtype=torch.float32, device=device)

    # ---- Create mask ----
    mask = torch.zeros_like(data, dtype=torch.bool, device=device)  # False = observed, True = missing
    for col in args.mask_columns:
        mask[:, col] = True

    test_dataset = TensorDataset(data, mask)
    test_dataloader = DataLoader(test_dataset,
                             batch_size=args.batch_size,
                             shuffle=False)

    # ---- Load trained model ----
    #model = VAEAC(one_hot_max_sizes)
    
    networks = get_imputation_networks(one_hot_max_sizes)
    
    model = VAEAC(
        networks['reconstruction_log_prob'],
        networks['proposal_network'],
        networks['prior_network'],
        networks['generative_network']
    )
    model.load_state_dict(torch.load(args.model_file, map_location=device))
    model.to(device)
    model.eval()

    # ---- Imputation ----
    #imputations = []
    results = [[] for _ in range(args.num_imputations)]
    with torch.no_grad():
        for start in tqdm(range(0, data.size(0), args.batch_size), desc="Imputing"):
            batch_data = data[start:start + args.batch_size].clone()
            batch_mask = mask[start:start + args.batch_size]

            # Model input: masked positions set to 0
            batch_input = batch_data.clone()
            batch_input[batch_mask] = 0

            # get generative parameters from one sample
            rec_params = model.generate_reconstructions_params(batch_input, batch_mask, K=1)
            
            #print("rec_params shape:", rec_params.shape)
            #print("type:", type(rec_params))
            #print(rec_params.shape if torch.is_tensor(rec_params) else [p.shape for p in rec_params])

            # shape: [batch, K, D, param_dim] (depending on feature types)
            # take the first sample
            #rec_params = rec_params[:, 0, :, :]
            if rec_params.dim() == 4:   # [batch, K, D, param_dim]
                rec_params = rec_params[:, 0, :, :]
            elif rec_params.dim() == 3: # [batch, D, param_dim]
                pass  # already in right shape
            else:
                raise ValueError(f"Unexpected rec_params shape {rec_params.shape}")
            
            rec_params = rec_params.squeeze(1)
            #sampler=networks['sampler']
            
            # Extract mutation logits (col 19, 5 categories)
            mutation_logits = extract_logits_for_column(rec_params, one_hot_max_sizes, col_index=19)

            # Convert to probabilities
            mutation_probs = F.softmax(mutation_logits, dim=-1)  # [batch, 5]

            print("Mutation probabilities:", mutation_probs[:5].cpu().numpy())

            #print("Mutation probabilities for this batch:", mutation_probs.cpu().numpy())

            #print(mutation_probs.shape)

            # Get generative distribution parameters
            samples_params = model.generate_samples_params(
                batch_input,
                batch_mask,
                args.num_imputations
            )

            # For each imputation sample
            for sample_i in range(args.num_imputations):
                sample_params = samples_params[:, sample_i]
                imputed_values = networks['sampler'](sample_params)

                # Start from original batch and replace masked entries only
                final_sample = batch_data.clone()
                final_sample[batch_mask] = imputed_values[batch_mask]

                results[sample_i].append(final_sample.cpu())
            
            print('Getting per_patient_iwae:')
             
            per_patient_ll = get_per_patient_iwae(
            dataloader=test_dataloader,
            mask_generator=lambda batch: batch[1],  # extract mask from (data, mask)
            batch_size=args.batch_size,
            model=model,
            num_samples=100,
            verbose=True
            )
             
    results = [torch.cat(r, dim=0) for r in results]  # each [N, D]
    result = torch.stack(results, dim=1)              # [N, num_imputations, D]

    # If only 1 imputation requested, squeeze it
    if args.num_imputations == 1:
        result = result[:, 0, :]  # [N, D]
    else:
    # Keep all imputations stacked
        result = result.reshape(-1, result.shape[-1])  # [N*num_imputations, D]

    # Denormalize final output
    result = result * norm_std[None] + norm_mean[None]
    np.savetxt(args.output_file, result.numpy(), delimiter='\t')
    print(f"Imputations saved to {args.output_file}")

# per_patient_ll is now a list of log-likelihoods, one per row
#import pandas as pd
    df = pd.DataFrame({"log_likelihood": per_patient_ll})
    df.to_csv("per_patient_loglik_v2.csv", index=False)


if __name__ == "__main__":
    main()

