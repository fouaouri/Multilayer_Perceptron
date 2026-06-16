import sys
import pandas as pd
import numpy as np
import argparse

def split_dataset(dataset_path, train_size, seed=42):
    print("data :", dataset_path)
    try:
        df = pd.read_csv(dataset_path)
    except Exception as e:
        print(f"Error reading file: {e}")
        return
    np.random.seed(seed)
    shuffled_df = df.sample(frac=1, random_state=seed).reset_index(drop=True)

    total_rows = len(shuffled_df)
    train_count = int(total_rows * train_size)

    train_set = shuffled_df.iloc[:train_count]
    valid_set = shuffled_df.iloc[train_count:]

    train_set.to_csv("data_training.csv", index=False, header=False)
    valid_set.to_csv("data_validation.csv", index=False, header=False)
    
    print(f"Dataset successfully split with seed {seed}:")
    print(f" -> Training set shape  : {train_set.shape}")
    print(f" -> Validation set shape: {valid_set.shape}")

def main():
    parser = argparse.ArgumentParser(description="Split dataset into training and validation sets.")
    parser.add_argument("--dataset", type=str, required=True, help="Path to the original dataset.csv")
    parser.add_argument("--seed", type=int, default=42, help="Seed for random reproducibility")
    
    args = parser.parse_args()
    split_dataset(args.dataset, 0.8, seed=args.seed)

if __name__ == "__main__":
    main()