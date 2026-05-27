import pandas as pd

def load_and_clean_data(file_path):
    """
    Loads the PaySim dataset, engineers fraud-detection features, 
    and prepares the data for machine learning.
    """
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)

    print("Engineering features...")
    # 1. Balance Error Features
    df['errorBalanceOrig'] = df['newbalanceOrig'] + df['amount'] - df['oldbalanceOrg']
    df['errorBalanceDest'] = df['oldbalanceDest'] + df['amount'] - df['newbalanceDest']

    # 2. Drop unnecessary string columns
    columns_to_drop = ['nameOrig', 'nameDest', 'isFlaggedFraud']
    df_clean = df.drop(columns=columns_to_drop)

    # 3. One-hot encode the transaction 'type'
    df_clean = pd.get_dummies(df_clean, columns=['type'], drop_first=True)
    
    # 4. Convert all to float for XGBoost compatibility
    df_clean = df_clean.astype(float)

    print(f"Pipeline complete! Final shape: {df_clean.shape}")
    return df_clean

# A quick test block that only runs if you execute this file directly
if __name__ == "__main__":
    test_df = load_and_clean_data('data/PS_20174392719_1491204439457_log.csv')
    print(test_df.head())