import argparse
import pickle
import torch
import numpy as np
from math import ceil
from copy import deepcopy
from tqdm import tqdm
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from datasets import compute_normalization
from imputation_networks import get_imputation_networks
from train_utils import extend_batch, get_validation_iwae
from VAEAC import VAEAC


def main():
    parser = argparse.ArgumentParser(description="Train VAEAC model and save checkpoint.")
    parser.add_argument('--input_file', type=str, required=True)
    parser.add_argument('--one_hot_max_sizes', type=int, nargs='+', required=True)
    parser.add_argument('--epochs', type=int, required=True)
    parser.add_argument('--validation_ratio', type=float, required=True)
    parser.add_argument('--validation_iwae_num_samples', type=int, default=25)
    parser.add_argument('--validations_per_epoch', type=int, default=1)
    parser.add_argument('--model_file', type=str, default="vaeac_model.pt")
    parser.add_argument('--metadata_file', type=str, default="vaeac_metadata.pkl")
    args = parser.parse_args()

    one_hot_max_sizes = args.one_hot_max_sizes
    raw_data = np.loadtxt(args.input_file, delimiter='\t')
    raw_data = torch.from_numpy(raw_data).float()

    # Normalization
    norm_mean, norm_std = compute_normalization(raw_data, one_hot_max_sizes)
    norm_std = torch.max(norm_std, torch.tensor(1e-9))
    data = (raw_data - norm_mean[None]) / norm_std[None]

    use_cuda = torch.cuda.is_available()
    num_workers = 0

    # Model setup
    networks = get_imputation_networks(one_hot_max_sizes)
    model = VAEAC(
        networks['reconstruction_log_prob'],
        networks['proposal_network'],
        networks['prior_network'],
        networks['generative_network']
    )
    if use_cuda:
        model = model.cuda()
    optimizer = networks['optimizer'](model.parameters())
    batch_size = networks['batch_size']
    mask_generator = networks['mask_generator']
    vlb_scale_factor = networks.get('vlb_scale_factor', 1)

    # Train/val split
    val_size = ceil(len(data) * args.validation_ratio)
    val_indices = np.random.choice(len(data), val_size, False)
    val_indices_set = set(val_indices)
    train_indices = [i for i in range(len(data)) if i not in val_indices_set]
    train_data = data[train_indices]
    val_data = data[val_indices]

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=True, num_workers=num_workers)

    validation_batches = ceil(len(train_loader) / args.validations_per_epoch)
    validation_iwae = []
    train_vlb = []
    best_state = None

    for epoch in range(args.epochs):
        iterator = tqdm(train_loader, desc=f"Epoch {epoch+1}")
        avg_vlb = 0

        for i, batch in enumerate(iterator):
            if any([
                i == 0 and epoch == 0,
                i % validation_batches == validation_batches - 1,
                i + 1 == len(train_loader)
            ]):
                val_iwae = get_validation_iwae(val_loader, mask_generator,
                                               batch_size, model,
                                               args.validation_iwae_num_samples,
                                               True)
                validation_iwae.append(val_iwae)
                train_vlb.append(avg_vlb)

                if max(validation_iwae[::-1]) <= val_iwae:
                    best_state = deepcopy(model.state_dict())

            batch = extend_batch(batch, train_loader, batch_size)
            mask = mask_generator(batch)
            if use_cuda:
                batch = batch.cuda()
                mask = mask.cuda()

            optimizer.zero_grad()
            vlb = model.batch_vlb(batch, mask).mean()
            (-vlb / vlb_scale_factor).backward()
            optimizer.step()

            avg_vlb += (float(vlb) - avg_vlb) / (i + 1)
            iterator.set_description(f"Train VLB: {avg_vlb:.4f}")

    # Save best model
    torch.save(best_state if best_state else model.state_dict(), args.model_file)

    # Save metadata
    with open(args.metadata_file, 'wb') as f:
        pickle.dump({
        'one_hot_max_sizes': one_hot_max_sizes,
        'norm_mean': norm_mean,
        'norm_std': norm_std,
        'batch_size': networks['batch_size'],
        'vlb_scale_factor': networks.get('vlb_scale_factor', 1)
        }, f)

    print(f"Model saved to {args.model_file}")
    print(f"Metadata saved to {args.metadata_file}")

    # Save losses
    np.save("train_vlb.npy", np.array(train_vlb))
    np.save("val_iwae.npy", np.array(validation_iwae))

    # Plot
    plt.figure(figsize=(8,5))
    plt.plot(train_vlb, label="Train VLB (ELBO)")
    plt.plot(validation_iwae, label="Validation IWAE")
    plt.xlabel("Validation checkpoints")
    plt.ylabel("Loss (log-likelihood bound)")
    plt.title("Training vs Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig("training_curve.png")
    plt.close()

if __name__ == "__main__":
    main()

