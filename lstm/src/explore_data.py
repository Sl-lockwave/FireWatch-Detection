
import pandas as pd

FILE = "data/Algerian_forest_fires_dataset.csv"

# 1. Show the first 5 raw lines of the file, exactly as written
print("=== RAW FIRST LINES ===")
with open(FILE, encoding="utf-8") as f:
    for i in range(5):
        print(f.readline().strip())

# 2. Load the file with pandas
df = pd.read_csv(FILE)

# 3. Look at the table
print("\n=== FIRST ROWS ===")
print(df.head())

print("\n=== SHAPE (rows, columns) ===")
print(df.shape)

print("\n=== COLUMN NAMES ===")
print(list(df.columns))   # list() makes hidden spaces easier to see

print("\n=== COLUMN TYPES ===")
print(df.dtypes)

# 4. Find rows that are not real days (the "day" column should be a number)
if "day" in df.columns:
    not_numbers = df[pd.to_numeric(df["day"], errors="coerce").isna()]
    print("\n=== ROWS WHERE 'day' IS NOT A NUMBER ===")
    print(not_numbers)