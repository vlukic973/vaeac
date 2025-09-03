import argparse
import pickle
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import DataLoader
from imputation_networks import get_imputation_networks

from train_utils import extend_batch
from VAEAC import VAEAC


def main():
    parser = argparse.ArgumentParser(description="Conditional imputation using trained VAEAC.")
    parser.add_argument('--input_file', type=str, required=True)
    parser.add_argument('--output_file', type=str, required=True)
    parser.add_argument('--model_file', type=str, required=True)
    parser.add_argument('--metadata_file', type=str, required=True)
    parser.add_argument('--mask_columns', type=int, nargs='+', required=True,
                        help='Column indices (0-based) to mask regardless of original NaNs')
    parser.add_argument('--num_imputations', type=int, default=5)
    args = parser.parse_args()

    # Load metadata
    #with open(args.metadata_file, 'rb') as f:
    #    meta = pickle.load(f)

    #norm_mean = meta['norm_mean']
    #norm_std = meta['norm_std']
    #one_hot_max_sizes = meta['one_hot_max_sizes']
    #batch_size = meta['batch_size']
    #networks = meta['networks']

    with open(args.metadata_file, 'rb') as f:
        meta = pickle.load(f)

    one_hot_max_sizes = meta['one_hot_max_sizes']
    norm_mean = meta['norm_mean']
    norm_std = meta['norm_std']
    batch_size = meta['batch_size']
    vlb_scale_factor = meta['vlb_scale_factor']

    # Recreate networks for inference
    networks = get_imputation_networks(one_hot_max_sizes)

    # Load model
    model = VAEAC(
        networks['reconstruction_log_prob'],
        networks['proposal_network'],
        networks['prior_network'],
        networks['generative_network']
    )
    model.load_state_dict(torch.load(args.model_file))
    use_cuda = torch.cuda.is_available()
    if use_cuda:
        model = model.cuda()
    model.eval()

    # Load and normalize data
    raw_data = np.loadtxt(args.input_file, delimiter='\t')
    raw_data_t = torch.from_numpy(raw_data).float()
    data = (raw_data_t - norm_mean[None]) / norm_std[None]

    # Build mask (NaNs or forced mask columns)
    mask = ~torch.isnan(raw_data_t)
    for col in args.mask_columns:
        mask[:, col] = False
        data[:, col] = 0

    mask = mask.float()

    # DataLoader
    dataset = list(zip(data, mask))
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    results = [[] for _ in range(args.num_imputations)]
    with torch.no_grad():
        for batch_data, batch_mask in tqdm(dataloader, desc="Imputing"):
            #batch_data = np.array(batch_data, dtype=np.float32)
            batch_data = torch.tensor(np.array(batch_data, dtype=np.float32))
            batch_data_ext = extend_batch(batch_data, dataloader, batch_size)
            batch_mask_ext = extend_batch(batch_mask, dataloader, batch_size)

            if use_cuda:
                batch_data = batch_data.cuda()
                batch_data_ext = batch_data_ext.cuda()
                batch_mask_ext = batch_mask_ext.cuda()

            samples_params = model.generate_samples_params(batch_data_ext,
                                                           batch_mask_ext,
                                                           args.num_imputations)
            samples_params = samples_params[:batch_data.shape[0]]

            batch_zeroed = batch_data.clone()
            batch_zeroed[batch_mask.bool()] = batch_data[batch_mask.bool()]
            batch_zeroed[~batch_mask.bool()] = 0

            for i in range(args.num_imputations):
                sample_params = samples_params[:, i]
                sample = networks['sampler'](sample_params)
                sample[batch_mask.bool()] = 0
                sample += batch_zeroed
                results[i].append(sample.cpu())

    for i in range(len(results)):
        results[i] = torch.cat(results[i]).unsqueeze(1)
    result = torch.cat(results, 1)
    result = result.view(result.shape[0] * result.shape[1], result.shape[2])
    result = result * norm_std[None] + norm_mean[None]
    np.savetxt(args.output_file, result.numpy(), delimiter='\t')
    print(f"Imputations saved to {args.output_file}")


if __name__ == "__main__":
    main()


