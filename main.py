import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from abc_optimizer import ABC_Optimizer
import os

def run_simulation():
    print("--- IEEE TCC: PCA-ABC Energy Modeling Framework ---")
    
    # 1. Load Bitbrains Data
    file_path = 'bitbrains_sample.csv' # Reading from root directory
    
    if os.path.exists(file_path):
        print(f"Loading data from {file_path}...")
        df_raw = pd.read_csv(file_path)
        # Selecting numeric columns only for PCA
        df = df_raw.select_dtypes(include=[np.number]).dropna().iloc[:500, :4]
    else:
        print("CSV not found, using simulated data for demonstration...")
        data = np.random.rand(500, 4) 
        df = pd.DataFrame(data, columns=['CPU', 'Memory', 'Disk', 'Network'])

    # 2. PCA Analysis (Ref: Figure S3 in Supplemental)
    pca = PCA(n_components=3)
    pca_features = pca.fit_transform(df)
    print(f"PCA complete. Cumulative Variance: {np.sum(pca.explained_variance_ratio_)*100:.2f}%")

    # 3. ABC Optimization (Ref: Algorithm 1)
    abc = ABC_Optimizer(n_bees=20, mcn=50)
    best_weights = abc.optimize(pca_features)

    print("\nOptimized Allocation Weights:")
    print(f"Alpha (CPU): {best_weights[0]:.4f}")
    print(f"Beta (Memory/IO): {best_weights[1]:.4f}")
    print(f"Gamma (Network): {best_weights[2]:.4f}")

    # 4. Output Results
    plt.figure(figsize=(8,4))
    plt.bar(['Alpha', 'Beta', 'Gamma'], best_weights, color=['blue', 'green', 'orange'])
    plt.title("Optimized Resource Weights")
    
    # Check if results folder exists, if not, save in current directory
    if not os.path.exists('results'):
        plt.savefig('weight_distribution.png')
    else:
        plt.savefig('results/weight_distribution.png')
        
    print("\nVisual results saved successfully.")

if __name__ == "__main__":
    run_simulation()
