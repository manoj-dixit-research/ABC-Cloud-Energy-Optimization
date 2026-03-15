import numpy as np

class ABC_Optimizer:
    def __init__(self, n_bees=30, mcn=100):
        self.n_bees = n_bees
        self.mcn = mcn # Max Cycle Number

    def fitness_function(self, weights, features):
        # Simulation of Equation (6) for energy prediction accuracy
        # Higher is better
        score = np.dot(features, weights)
        return np.mean(score)

    def optimize(self, features):
        # 1. Initialize Population (Random weights Alpha, Beta, Gamma)
        population = np.random.dirichlet(np.ones(3), size=self.n_bees)
        best_sol = population[0]
        best_fitness = -1

        for cycle in range(self.mcn):
            # Employed & Onlooker Bee Simulation
            for i in range(self.n_bees):
                candidate = population[i] + np.random.uniform(-0.1, 0.1, 3)
                candidate = np.clip(candidate, 0, 1)
                candidate /= candidate.sum() # Normalize

                fit = self.fitness_function(candidate, features)
                if fit > best_fitness:
                    best_fitness = fit
                    best_sol = candidate
            
            # Scout Bee logic (Reset if no improvement - Simplified)
            if cycle % 20 == 0:
                population[np.random.randint(0, self.n_bees)] = np.random.dirichlet(np.ones(3))

        return best_sol