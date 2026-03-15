import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from abc_optimizer import ABC_Optimizer

def run_simulation():
    print("--- IEEE TCC: PCA-ABC Energy Modeling Framework ---")
    
    # Simulating Bitbrains GWA-T-12 Data (CPU, Memory, Disk, Network)
    # In Code Ocean, you will place your sample CSV in 'data/' folder
    data = np.random.rand(500, 4) 
    columns = ['CPU', 'Memory', 'Disk', 'Network']
    df = pd.DataFrame(data, columns=columns)

    # 1. PCA Analysis (Ref: Figure S3 in Supplemental)
    pca = PCA(n_components=3)
    pca_features = pca.fit_transform(df)
    print(f"PCA complete. Cumulative Variance: {np.sum(pca.explained_variance_ratio_)*100:.2f}%")

    # 2. ABC Optimization (Ref: Algorithm 1)
    abc = ABC_Optimizer(n_bees=20, mcn=50)
    best_weights = abc.optimize(pca_features)

    print("\nOptimized Allocation Weights:")
    print(f"Alpha (CPU): {best_weights[0]:.4f}")
    print(f"Beta (Memory/IO): {best_weights[1]:.4f}")
    print(f"Gamma (Network): {best_weights[2]:.4f}")

    # 3. Output for Code Ocean results
    plt.figure(figsize=(8,4))
    plt.bar(['Alpha', 'Beta', 'Gamma'], best_weights, color=['blue', 'green', 'orange'])
    plt.title("Optimized Resource Weights")
    plt.savefig('results/weight_distribution.png') # Results folder in Code Ocean
    print("\nVisual results saved in 'results/' folder.")

if __name__ == "__main__":
    run_simulation()