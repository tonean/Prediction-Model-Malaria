import pandas as pd

# Load your malaria dataset (update file path if needed)
file_path = "/Users/toneanmorgan/Desktop/Malaria_Model_Prediction/data/malaria_data.xlsx"
malaria_data = pd.read_excel(file_path)

# Print basic information about the dataset
print("\nDataset Info:")
print(f"Shape of data: {malaria_data.shape}")
print("\nFirst few rows:")
print(malaria_data.head())

# Print all column names
print("\nAll columns in dataset:")
for col in malaria_data.columns:
    print(f"- {col}")

# Check for the specific column we're looking for
target_col = "Presumed and confirmed"
if target_col in malaria_data.columns:
    print(f"\nColumn '{target_col}' found!")
    print(f"Sample values:\n{malaria_data[target_col].head()}")
else:
    print(f"\nColumn '{target_col}' not found!")
    print("Similar column names that might match:")
    for col in malaria_data.columns:
        if any(word in col.lower() for word in ['presumed', 'confirmed', 'malaria']):
            print(f"- {col}")