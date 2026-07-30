
import os
import pandas as pd
import numpy as np
import cv2

# Define directories
dirs = ['data', 'data/images', 'notebooks', 'src', 'models']

for d in dirs:
    os.makedirs(d, exist_ok=True)
    print(f"Created directory: {d}")

# 1. Generate Structured Log Data (CSV)
# Scenario: Server logs with CPU usage, Memory usage, Request count, and Anomaly label
n_samples = 1000
data = {
    'Timestamp': pd.date_range(start='2024-01-01', periods=n_samples, freq='H'),
    'CPU_Usage': np.random.normal(loc=50, scale=10, size=n_samples),
    'Memory_Usage': np.random.normal(loc=60, scale=15, size=n_samples),
    'Request_Count': np.random.poisson(lam=100, size=n_samples),
    'Error_Rate': np.random.exponential(scale=2, size=n_samples)
}

df = pd.DataFrame(data)

# Introduce anomalies logic for 'Label' (0: Normal, 1: Anomaly)
# Anomalies: High CPU (> 80), Low Memory (< 20) or High Error Rate (> 10)
def labeling(row):
    if row['CPU_Usage'] > 80 or row['Memory_Usage'] < 20 or row['Error_Rate'] > 10:
        return 1
    return 0

df['Label'] = df.apply(labeling, axis=1)

# Add some missing values and duplicates for data cleaning step
df.loc[np.random.choice(df.index, 20), 'CPU_Usage'] = np.nan
df = pd.concat([df, df.sample(10)], ignore_index=True)

df.to_csv('data/structured_log.csv', index=False)
print("Created data/structured_log.csv")

# 2. Generate Dummy Images for CNN/CV
# Create 2 classes: Circle (0) and Rectangle (1)
# 20 images each
for i in range(20):
    # Circle Image
    img_circle = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(img_circle, (32, 32), 15, 255, -1)
    cv2.imwrite(f'data/images/circle_{i}.png', img_circle)
    
    # Rectangle Image
    img_rect = np.zeros((64, 64), dtype=np.uint8)
    cv2.rectangle(img_rect, (16, 16), (48, 48), 255, -1)
    cv2.imwrite(f'data/images/rect_{i}.png', img_rect)

print("Created dummy images in data/images/")
