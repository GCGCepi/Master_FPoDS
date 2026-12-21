#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 11:28:06 2026

@author: ignasi
"""
import random
import csv

def generate_genomic_dataset(
    filename="genomic_ga_dataset.csv",
    num_sequences=1000,
    seq_length=200,
    target_motif="GATTACAGAT",
    exact_matches=5,
    near_matches=25
):
    bases = ['A', 'C', 'G', 'T']
    motif_len = len(target_motif)
    dataset = []

    for i in range(num_sequences):
        # Generate random background DNA
        seq = [random.choice(bases) for _ in range(seq_length)]
        insert_pos = random.randint(0, seq_length - motif_len)
        label = "background"

        # Inject exact target motif
        if i < exact_matches:
            seq[insert_pos : insert_pos + motif_len] = list(target_motif)
            label = f"exact_match_at_{insert_pos}"
        
        # Inject mutated motif (1 or 2 SNPs) to create a fitness gradient
        elif i < exact_matches + near_matches:
            mutated = list(target_motif)
            for _ in range(random.randint(1, 2)):
                mut_idx = random.randint(0, motif_len - 1)
                mutated[mut_idx] = random.choice([b for b in bases if b != mutated[mut_idx]])
            seq[insert_pos : insert_pos + motif_len] = mutated
            label = f"near_match_at_{insert_pos}"

        dataset.append((f"SEQ_{i+1:04d}", "".join(seq), label))

    # Shuffle so matches aren't all at the top
    random.shuffle(dataset)

    with open(filename, mode="w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["sequence_id", "genome_sequence", "ground_truth"])
        writer.writerows(dataset)

    print(f"Generated {filename} with {num_sequences} sequences.")

if __name__ == "__main__":
    generate_genomic_dataset()
