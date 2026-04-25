import argparse
import copy
import os

from models.load_model import load_model
from data.cifar import get_cifar100_calibration_loader
from data.wikitext import get_wikitext_calibration_loader
from pruning.wanda import apply_wanda
from pruning.sparsegpt import apply_sparsegpt
from export.extract_layers import get_linear_layers
from export.save_sparse import save_sparse_model_npz


SPARSITIES = [0.5, 0.6, 0.7, 0.8, 0.9]


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--model", type=str, required=True,
                        choices=["vit", "gpt2", "tinyllama"])

    parser.add_argument("--dataset", type=str, required=True,
                        choices=["cifar100", "wikitext2"])

    parser.add_argument("--pruning", type=str, required=True,
                        choices=["wanda", "sparsegpt"])

    parser.add_argument("--output_dir", type=str, default="outputs/sparse_matrices")
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--num_calib_batches", type=int, default=16)
    parser.add_argument("--block_size", type=int, default=128)

    args = parser.parse_args()

    print(f"Loading model: {args.model}")
    model, processor_or_tokenizer, device = load_model(args.model)

    print(f"Loading dataset: {args.dataset}")
    if args.dataset == "cifar100":
        calib_loader = get_cifar100_calibration_loader(
            processor=processor_or_tokenizer,
            batch_size=args.batch_size,
        )
    else:
        calib_loader = get_wikitext_calibration_loader(
            tokenizer=processor_or_tokenizer,
            batch_size=args.batch_size,
            block_size=args.block_size,
        )

    for sparsity in SPARSITIES:
        print("=" * 80)
        print(f"Running {args.pruning} pruning at sparsity={sparsity}")

        pruned_model = copy.deepcopy(model)

        if args.pruning == "wanda":
            apply_wanda(
                model=pruned_model,
                calib_loader=calib_loader,
                device=device,
                sparsity=sparsity,
                num_calib_batches=args.num_calib_batches,
            )

        elif args.pruning == "sparsegpt":
            apply_sparsegpt(
                model=pruned_model,
                calib_loader=calib_loader,
                device=device,
                sparsity=sparsity,
                num_calib_batches=args.num_calib_batches,
            )

        layers = get_linear_layers(pruned_model)

        save_dir = os.path.join(
            args.output_dir,
            args.model,
            args.pruning,
            f"sparsity_{int(sparsity * 100)}",
        )

        save_sparse_model_npz(
            layers=layers,
            output_dir=save_dir,
        )

        print(f"Saved sparse matrices to: {save_dir}")


if __name__ == "__main__":
    main()