import argparse
import copy
import csv
import math
import os

import torch

from models.load_model import load_model
from data.cifar import get_cifar100_calibration_loader
from data.wikitext import get_wikitext_calibration_loader, get_wikitext_eval_loader
from pruning.wanda import apply_wanda
from pruning.sparsegpt import apply_sparsegpt
from export.extract_layers import get_linear_layers
from export.save_sparse import save_sparse_model_npz


def compute_perplexity(model, loader, device, max_batches=None):
    model.eval()
    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if max_batches is not None and i >= max_batches:
                break
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_nll += out.loss.item() * input_ids.numel()
            total_tokens += input_ids.numel()
    return math.exp(total_nll / total_tokens)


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
    parser.add_argument("--eval", action="store_true",
                        help="Compute wikitext-2 test perplexity before and after pruning (GPT-2/TinyLlama only)")
    parser.add_argument("--num_eval_batches", type=int, default=32,
                        help="Max batches to use for perplexity eval (default: 32)")
    parser.add_argument("--eval_output_dir", type=str, default=None,
                        help="Directory for pruned_eval.csv (default: same as --output_dir)")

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

    run_eval = args.eval and args.model in ("gpt2", "tinyllama")
    if args.eval and not run_eval:
        print(f"NOTE: --eval skipped for {args.model} (ViT head is uninitialized, accuracy uninformative)")

    if run_eval:
        eval_loader = get_wikitext_eval_loader(
            tokenizer=processor_or_tokenizer,
            batch_size=4,
            block_size=args.block_size,
        )
        baseline_ppl = compute_perplexity(model, eval_loader, device, max_batches=args.num_eval_batches)
        print(f"Baseline perplexity (unpruned, {args.num_eval_batches} batches): {baseline_ppl:.2f}")

        eval_out_dir = args.eval_output_dir if args.eval_output_dir else args.output_dir
        eval_csv_path = os.path.join(eval_out_dir, "pruned_eval.csv")
        os.makedirs(eval_out_dir, exist_ok=True)
        write_header = not os.path.exists(eval_csv_path)
        eval_csv = open(eval_csv_path, "a", newline="")
        csv_writer = csv.writer(eval_csv)
        if write_header:
            csv_writer.writerow(["model", "pruning", "sparsity", "baseline_ppl", "pruned_ppl", "delta_ppl_pct"])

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

        if run_eval:
            pruned_ppl = compute_perplexity(pruned_model, eval_loader, device, max_batches=args.num_eval_batches)
            delta_pct = (pruned_ppl - baseline_ppl) / baseline_ppl * 100
            print(f"  Pruned perplexity at sparsity={sparsity}: {pruned_ppl:.2f} (Δ {delta_pct:+.1f}%)")
            csv_writer.writerow([args.model, args.pruning, sparsity, f"{baseline_ppl:.2f}",
                                  f"{pruned_ppl:.2f}", f"{delta_pct:.1f}"])
            eval_csv.flush()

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

    if run_eval:
        eval_csv.close()


if __name__ == "__main__":
    main()