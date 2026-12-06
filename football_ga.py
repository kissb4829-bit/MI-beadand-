#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Sportanalitikai keret-optimalizálás Genetikus Algoritmussal (1-4-4-2 formáció)
Szerző: Kiss Balázs (Neptun: GH044N)
Intézmény: Miskolci Egyetem, Gazdaságtudományi Kar
Megjegyzés: A genetikus algoritmus minden komponense (inicializálás, fitnesz-kiértékelés,
versenyszelekció, pozícióőrző keresztezés, génmutáció, elitizmus) külső GA-könyvtár
használata nélkül, tiszta Python nyelven került implementálásra.
"""

import random
import math
import numpy as np
import matplotlib.pyplot as plt


def generate_player_database(seed=42):
    """60 fős szintetikus, sportanalitikai statisztikákkal ellátott játékosadatbázis."""
    random.seed(seed)
    np.random.seed(seed)

    positions = {'GK': 10, 'DEF': 20, 'MID': 18, 'FWD': 12}
    first_names = [
        "Adam", "Bence", "Csaba", "Daniel", "Erik", "Ferenc", "Gabor", "Henrik", "Istvan", "Janos",
        "Kornel", "Laszlo", "Mate", "Norbert", "Oliver", "Peter", "Roland", "Sandor", "Tamas", "Zoltan",
        "Luka", "Mateo", "Marco", "Lucas", "Liam", "Noah", "Julian", "Leon", "Kai", "Hugo"
    ]
    last_names = [
        "Kovacs", "Nagy", "Szabo", "Toth", "Horvath", "Varga", "Kiss", "Molnar", "Nemeth", "Farkas",
        "Balogh", "Papp", "Takacs", "Juhasz", "Lakatos", "Meszaros", "Olah", "Simon", "Racz", "Fekete",
        "Silva", "Rossi", "Muller", "Dubois", "Garcia", "Bauer", "Vidal", "Costa", "Novak", "Lindqvist"
    ]

    players = []
    used_names = set()
    pid = 1

    for pos, count in positions.items():
        for _ in range(count):
            while True:
                name = f"{random.choice(first_names)} {random.choice(last_names)}"
                if name not in used_names:
                    used_names.add(name)
                    break

            tier = np.random.beta(2.2, 2.8)
            if pos == 'GK':
                cost = round(2.0 + tier * 14.0, 2)
                perf = round(42.0 + tier * 48.0 + np.random.normal(0, 4.5), 2)
            elif pos == 'DEF':
                cost = round(2.5 + tier * 17.5, 2)
                perf = round(45.0 + tier * 52.0 + np.random.normal(0, 5.0), 2)
            elif pos == 'MID':
                cost = round(3.0 + tier * 21.0, 2)
                perf = round(48.0 + tier * 58.0 + np.random.normal(0, 5.5), 2)
            else:
                cost = round(3.5 + tier * 23.5, 2)
                perf = round(50.0 + tier * 62.0 + np.random.normal(0, 6.0), 2)

            players.append({
                'id': pid,
                'name': name,
                'pos': pos,
                'cost': max(1.5, cost),
                'perf': max(30.0, perf)
            })
            pid += 1

    idx_by_pos = {
        pos: [i for i, p in enumerate(players) if p['pos'] == pos]
        for pos in ['GK', 'DEF', 'MID', 'FWD']
    }
    return players, idx_by_pos


class FootballSquadGA:
    """Saját fejlesztésű Genetikus Algoritmus 1-4-4-2 labdarúgó kezdőcsapat optimalizálásához."""

    def __init__(self, players, idx_by_pos, budget=100.0, pop_size=100, generations=150,
                 crossover_rate=0.85, mutation_rate=0.08, tournament_k=3, elitism=2, penalty_weight=25.0):
        self.players = players
        self.idx_by_pos = idx_by_pos
        self.budget = budget
        self.pop_size = pop_size
        self.generations = generations
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_k = tournament_k
        self.elitism = elitism
        self.penalty_weight = penalty_weight
        self.pos_map = ['GK'] + ['DEF'] * 4 + ['MID'] * 4 + ['FWD'] * 2

    def create_individual(self):
        """Kromoszóma generálása: [1 GK, 4 DEF, 4 MID, 2 FWD] ismétlődés nélkül."""
        return (
            random.sample(self.idx_by_pos['GK'], 1) +
            random.sample(self.idx_by_pos['DEF'], 4) +
            random.sample(self.idx_by_pos['MID'], 4) +
            random.sample(self.idx_by_pos['FWD'], 2)
        )

    def evaluate(self, individual):
        """Fitnesz függvény büntetőtaggal a költségvetési korlát (B) túllépése esetén."""
        total_perf = sum(self.players[i]['perf'] for i in individual)
        total_cost = sum(self.players[i]['cost'] for i in individual)

        if len(set(individual)) < 11:
            return -1e6, total_perf, total_cost

        excess = max(0.0, total_cost - self.budget)
        penalty = self.penalty_weight * (excess ** 1.5)
        fitness = total_perf - penalty
        return fitness, total_perf, total_cost

    def tournament_selection(self, population, fitnesses):
        """K-résztvevős versenyszelekció (Tournament Selection)."""
        competitors = random.sample(range(len(population)), self.tournament_k)
        best_idx = max(competitors, key=lambda idx: fitnesses[idx])
        return list(population[best_idx])

    def position_preserving_crossover(self, parent1, parent2):
        """Pozícióblokk-alapú egyenletes keresztezés (megőrzi az 1-4-4-2 szerkezetet)."""
        if random.random() > self.crossover_rate:
            return list(parent1), list(parent2)

        slices = [(0, 1), (1, 5), (5, 9), (9, 11)]
        child1, child2 = [], []
        for start, end in slices:
            if random.random() < 0.5:
                child1.extend(parent1[start:end])
                child2.extend(parent2[start:end])
            else:
                child1.extend(parent2[start:end])
                child2.extend(parent1[start:end])
        return child1, child2

    def mutate(self, individual):
        """Génszintű mutáció: véletlenszerű játékoscsere azonos posztról."""
        for gene_idx in range(11):
            if random.random() < self.mutation_rate:
                pos = self.pos_map[gene_idx]
                candidates = [p for p in self.idx_by_pos[pos] if p not in individual]
                if candidates:
                    individual[gene_idx] = random.choice(candidates)
        return individual

    def run(self):
        """Evolúciós ciklus futtatása."""
        population = [self.create_individual() for _ in range(self.pop_size)]
        best_fitness_hist = []
        avg_fitness_hist = []
        best_feasible_individual = None
        best_feasible_perf = -1.0
        best_feasible_cost = 0.0

        for _ in range(self.generations):
            evals = [self.evaluate(ind) for ind in population]
            fitnesses = [e[0] for e in evals]

            for ind, (_, perf, cost) in zip(population, evals):
                if cost <= self.budget and perf > best_feasible_perf:
                    best_feasible_perf = perf
                    best_feasible_cost = cost
                    best_feasible_individual = list(ind)

            best_fitness_hist.append(max(fitnesses))
            avg_fitness_hist.append(float(np.mean(fitnesses)))

            # Elitizmus
            sorted_indices = sorted(range(len(population)), key=lambda i: fitnesses[i], reverse=True)
            next_pop = [list(population[i]) for i in sorted_indices[:self.elitism]]

            # Új generáció létrehozása
            while len(next_pop) < self.pop_size:
                p1 = self.tournament_selection(population, fitnesses)
                p2 = self.tournament_selection(population, fitnesses)
                c1, c2 = self.position_preserving_crossover(p1, p2)
                next_pop.append(self.mutate(c1))
                if len(next_pop) < self.pop_size:
                    next_pop.append(self.mutate(c2))

            population = next_pop

        return {
            'best_individual': best_feasible_individual,
            'best_perf': best_feasible_perf,
            'best_cost': best_feasible_cost,
            'best_fitness_hist': best_fitness_hist,
            'avg_fitness_hist': avg_fitness_hist
        }


def main():
    players, idx_by_pos = generate_player_database(seed=42)
    budget_max = 100.0

    configs = [
        {"name": "Kísérlet 1 (Pop=20, Pm=0.01)", "pop": 20, "pm": 0.01, "pc": 0.80, "color": "#1f77b4", "ls": "--"},
        {"name": "Kísérlet 2 (Pop=50, Pm=0.05)", "pop": 50, "pm": 0.05, "pc": 0.85, "color": "#2ca02c", "ls": "-."},
        {"name": "Kísérlet 3 (Pop=100, Pm=0.08)", "pop": 100, "pm": 0.08, "pc": 0.85, "color": "#d62728", "ls": "-"},
        {"name": "Kísérlet 4 (Pop=100, Pm=0.25)", "pop": 100, "pm": 0.25, "pc": 0.85, "color": "#ff7f0e", "ls": ":"}
    ]

    results_summary = []
    for idx, cfg in enumerate(configs):
        perfs, costs = [], []
        rep_res = None
        for s in range(5):
            random.seed(100 + idx * 10 + s)
            np.random.seed(100 + idx * 10 + s)
            ga = FootballSquadGA(
                players, idx_by_pos, budget=budget_max, pop_size=cfg["pop"],
                generations=150, crossover_rate=cfg["pc"], mutation_rate=cfg["pm"]
            )
            res = ga.run()
            perfs.append(res['best_perf'])
            costs.append(res['best_cost'])
            if s == 0:
                rep_res = res

        results_summary.append({
            'cfg': cfg,
            'mean_perf': np.mean(perfs),
            'std_perf': np.std(perfs),
            'max_perf': np.max(perfs),
            'mean_cost': np.mean(costs),
            'rep_res': rep_res
        })

    print("=== KÍSÉRLETI EREDMÉNYEK ÖSSZESÍTÉSE (5 FUTTATÁS / KONFIGURÁCIÓ) ===")
    for r in results_summary:
        print(f"{r['cfg']['name']:30s} | Max: {r['max_perf']:.2f} | Átlag: {r['mean_perf']:.2f} ± {r['std_perf']:.2f} | Átl. költség: {r['mean_cost']:.2f}M EUR")

    best_overall = max(results_summary, key=lambda r: r['rep_res']['best_perf'])
    best_squad = [players[i] for i in best_overall['rep_res']['best_individual']]

    print("
=== LEGJOBB MEGTALÁLT KEZDŐCSAPAT (1-4-4-2) ===")
    for p in best_squad:
        print(f"{p['pos']:3s} | {p['name']:18s} | Költség: {p['cost']:5.2f}M EUR | xPerf: {p['perf']:5.2f} pont")
    print(f"Összesített költség: {sum(p['cost'] for p in best_squad):.2f}M / {budget_max:.2f}M EUR")
    print(f"Összesített várható teljesítmény: {sum(p['perf'] for p in best_squad):.2f} pont")


if __name__ == "__main__":
    main()
