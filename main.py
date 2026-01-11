import pandas as pd
from sklearn.model_selection import train_test_split
import os

os.makedirs('data', exist_ok=True)
file_path = 'data/diabetes_binary_health_indicators_BRFSS2015.csv'
df = pd.read_csv(file_path)

print(f"  Димензии: {df.shape}")
print(f"  Колони: {df.columns.tolist()}")
print(df.info())
print(df['Diabetes_binary'].value_counts())
print(df['Diabetes_binary'].value_counts(normalize=True) * 100)

print("\n Проверка за недостасуваат вредности:")
missing = df.isnull().sum()
if missing.sum() == 0:
    print("Нема недостасуваат вредности")
else:
    print(missing[missing > 0])

# split
print("  - 80% за offline.csv (тренирање)")
print("  - 20% за online.csv (streaming)")

offline_df, online_df = train_test_split(
    df,
    test_size=0.2,
    random_state=42,
    stratify=df['Diabetes_binary']
)
print(f"\nOffline множество: {offline_df.shape[0]:,} записи")
print(f"  Класа 0: {(offline_df['Diabetes_binary'] == 0).sum():,} ({(offline_df['Diabetes_binary'] == 0).sum() / len(offline_df) * 100:.2f}%)")
print(f"  Класа 1: {(offline_df['Diabetes_binary'] == 1).sum():,} ({(offline_df['Diabetes_binary'] == 1).sum() / len(offline_df) * 100:.2f}%)")
offline_df.to_csv('data/offline.csv', index=False)
online_df.to_csv('data/online.csv', index=False)
print(df.describe())
