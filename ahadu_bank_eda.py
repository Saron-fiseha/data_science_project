import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def run_ahadu_bank_eda():
    print("--- Starting Ahadu Bank Data Science EDA ---")
    
    # =========================================================
    # 1. LOAD THE DATASET (PANDAS)
    # =========================================================
    # We use index_col=0 because the first column in your CSV is an unnamed row index
    try:
        df = pd.read_csv("cs-training.csv", index_col=0)
        print(f"Successfully loaded data with {df.shape[0]} rows and {df.shape[1]} columns.\n")
    except FileNotFoundError:
        print("Error: 'cs-training.csv' not found. Please ensure the file is in the same folder as this script.")
        return

    # =========================================================
    # 2. DATA CLEANING & MANIPULATION (PANDAS & NUMPY)
    # =========================================================
    print("Cleaning missing values...")
    
    # Calculate median using Numpy for Monthly Income
    median_income = np.nanmedian(df['MonthlyIncome'])
    # Calculate mode for Dependents (using pandas)
    mode_dependents = df['NumberOfDependents'].mode()[0]
    
    # Fill missing values
    df['MonthlyIncome'] = df['MonthlyIncome'].fillna(median_income)
    df['NumberOfDependents'] = df['NumberOfDependents'].fillna(mode_dependents)
    
    print("Missing values resolved.\n")

    # =========================================================
    # 3. GROUPING AND AGGREGATION (PANDAS)
    # =========================================================
    print("Performing data aggregation...")
    
    # Group by the target variable to see the average profile of a defaulter vs non-defaulter
    profile_summary = df.groupby('SeriousDlqin2yrs').agg({
        'age': 'mean',
        'MonthlyIncome': 'mean',
        'NumberOfTimes90DaysLate': 'mean',
        'DebtRatio': 'mean'
    }).round(2)
    
    print("Average Borrower Profile grouped by Default Status (0=Good, 1=Default):")
    print(profile_summary)
    print("\n")

    # =========================================================
    # 4. DATA VISUALIZATION (MATPLOTLIB & SEABORN)
    # =========================================================
    print("Generating visualizations. Please close each window to view the next one...")
    
    # Set a clean visual style for our plots
    plt.style.use('seaborn-v0_8-whitegrid')

    # --- Plot 1: HISTOGRAM (Matplotlib) ---
    # Goal: Understand the age distribution of the bank's customers
    plt.figure(figsize=(8, 5))
    plt.hist(df['age'], bins=20, color='skyblue', edgecolor='black')
    plt.title('1. Histogram: Age Distribution of Borrowers')
    plt.xlabel('Age')
    plt.ylabel('Number of Borrowers')
    plt.show()

    # --- Plot 2: BAR CHART (Matplotlib) ---
    # Goal: Compare average number of times borrowers are 90+ days late, grouped by target variable
    plt.figure(figsize=(8, 5))
    avg_late = df.groupby('SeriousDlqin2yrs')['NumberOfTimes90DaysLate'].mean()
    # Using a bar chart to show the massive difference in late payments between good and bad loans
    plt.bar(['No Default (0)', 'Default (1)'], avg_late.values, color=['green', 'red'])
    plt.title('2. Bar Chart: Average 90+ Days Late grouped by Default Status')
    plt.ylabel('Avg Number of Times 90+ Days Late')
    plt.show()

    # --- Plot 3: SCATTERPLOT (Matplotlib & Numpy) ---
    # Goal: See if there is a relationship between Age and Income
    # We use np.log1p (logarithmic scale) on income because bank data usually has extreme outliers (e.g., billionaires)
    plt.figure(figsize=(8, 5))
    plt.scatter(df['age'], np.log1p(df['MonthlyIncome']), alpha=0.3, color='purple', s=10)
    plt.title('3. Scatterplot: Age vs. Monthly Income (Log Scale)')
    plt.xlabel('Age')
    plt.ylabel('Log of Monthly Income')
    plt.show()

    # --- Plot 4: LINE PLOT (Matplotlib & Pandas) ---
    # Goal: Show the trend of default rates across different ages
    plt.figure(figsize=(8, 5))
    # Calculate the mean (which acts as a percentage/rate) of defaults for every single age
    age_default_rate = df.groupby('age')['SeriousDlqin2yrs'].mean()
    
    # Plotting the trend line
    plt.plot(age_default_rate.index, age_default_rate.values, marker='o', color='orange', linestyle='-')
    plt.title('4. Line Plot: Default Rate Trend by Age')
    plt.xlabel('Age')
    plt.ylabel('Likelihood of Default (Percentage)')
    plt.xlim(20, 90) # Limit x-axis to realistic borrowing ages
    plt.show()

    # --- Plot 5: HEATMAP (Seaborn) ---
    # Goal: Understand the global relationship/correlation between ALL numerical variables
    plt.figure(figsize=(12, 8))
    # Calculate correlation matrix using Pandas
    correlation_matrix = df.corr()
    
    # Generate Heatmap using Seaborn
    sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='RdYlGn', linewidths=0.5)
    plt.title('5. Seaborn Heatmap: Global Correlation of All Features')
    plt.tight_layout()
    plt.show()
    
    print("EDA Complete! All visualizations rendered.")

if __name__ == "__main__":
    run_ahadu_bank_eda()