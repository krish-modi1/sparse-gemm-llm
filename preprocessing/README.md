how to run the script for preprocessing:

arguments:
--model: choose from gpt2, tinyllama, vit
--dataset: choose from wikitext2, cifar100
--pruning: choose from wanda (for now)
--batch_size (8)
--num_calib_batches: number of forward passes used to collect activations before pruning (8 -> 64 sequences are used)
--output_dir: 