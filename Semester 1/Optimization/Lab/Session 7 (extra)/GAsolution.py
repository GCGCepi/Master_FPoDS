#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec 21 11:49:16 2026

@author: ignasi
"""
import csv
import random

# --- Configuration ---
DATASET_FILE = "genomic_ga_dataset.csv"
MOTIF_LENGTH = 10
POPULATION_SIZE = 100
GENERATIONS = 150
MUTATION_RATE = 0.08
ELITISM_COUNT = 4
TOP_K_SEQUENCES = 15  # Focus fitness on the top K best-matching sequences
BASES = ['A', 'C', 'G', 'T']


def load_sequences(filename):
    """Loads genome sequences from the generated CSV."""
    sequences = []
    with open(filename, mode="r") as file:
        reader = csv.DictReader(file)
        for row in reader:
            sequences.append(row["genome_sequence"])
    return sequences


def create_individual(length):
    """Generates a random DNA string of length L."""
    return "".join(random.choice(BASES) for _ in range(length))


def score_against_sequence(candidate, sequence):
    """Finds the highest number of matching bases across all sliding windows."""
    cand_len = len(candidate)
    max_matches = 0

    for i in range(len(sequence) - cand_len + 1):
        window = sequence[i : i + cand_len]
        matches = sum(1 for a, b in zip(candidate, window) if a == b)
        if matches > max_matches:
            max_matches = matches
            if max_matches == cand_len:  # Early exit on exact match
                break

    return max_matches


def calculate_fitness(candidate, sequences):
    """
    Evaluates fitness by summing squared match scores of the top K sequences.
    Squaring rewards strong partial/exact motifs over random background matches.
    """
    scores = [score_against_sequence(candidate, seq) for seq in sequences]
    scores.sort(reverse=True)
    return sum(s ** 2 for s in scores[:TOP_K_SEQUENCES])


def tournament_selection(population, fitnesses, k=3):
    """Selects the fittest individual from k random contenders."""
    selected_indices = random.sample(range(len(population)), k)
    best_idx = max(selected_indices, key=lambda idx: fitnesses[idx])
    return population[best_idx]


def crossover(parent1, parent2):
    """Single-point crossover between two DNA strings."""
    point = random.randint(1, len(parent1) - 1)
    child1 = parent1[:point] + parent2[point:]
    child2 = parent2[:point] + parent1[point:]
    return child1, child2


def mutate(individual, mutation_rate):
    """Randomly mutates bases in the DNA string."""
    chars = list(individual)
    for i in range(len(chars)):
        if random.random() < mutation_rate:
            chars[i] = random.choice([b for b in BASES if b != chars[i]])
    return "".join(chars)


def run_genetic_algorithm():
    sequences = load_sequences(DATASET_FILE)
    print(f"Loaded {len(sequences)} sequences. Evolving motif of length {MOTIF_LENGTH}...\n")

    # 1. Initialize Population
    population = [create_individual(MOTIF_LENGTH) for _ in range(POPULATION_SIZE)]
    max_possible_fitness = TOP_K_SEQUENCES * (MOTIF_LENGTH ** 2)

    for gen in range(1, GENERATIONS + 1):
        # 2. Evaluate Fitness
        fitnesses = [calculate_fitness(ind, sequences) for ind in population]

        # Track Best Individual/Chromosome
        best_idx = max(range(len(population)), key=lambda i: fitnesses[i])
        best_ind = population[best_idx]
        best_fit = fitnesses[best_idx]

        if gen % 10 == 0 or best_fit == max_possible_fitness:
            print(f"Gen {gen:03d} | Best Motif: {best_ind} | Fitness: {best_fit}/{max_possible_fitness}")

        # Stop early if optimal motif is conserved across top K sequences
        if best_fit == max_possible_fitness:
            print("\nOptimal motif converged!")
            break

        # 3. Elitism (carry over top individuals unchanged)
        sorted_pop = [ind for _, ind in sorted(zip(fitnesses, population), reverse=True)]
        next_generation = sorted_pop[:ELITISM_COUNT]

        # 4. Selection, Crossover & Mutation
        while len(next_generation) < POPULATION_SIZE:
            p1 = tournament_selection(population, fitnesses)
            p2 = tournament_selection(population, fitnesses)
            c1, c2 = crossover(p1, p2)

            next_generation.append(mutate(c1, MUTATION_RATE))
            if len(next_generation) < POPULATION_SIZE:
                next_generation.append(mutate(c2, MUTATION_RATE))

        population = next_generation

    print(f"\nFinal Discovered Motif: {best_ind}")


if __name__ == "__main__":
    run_genetic_algorithm()

