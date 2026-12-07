import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

def generate_dataset(n_samples: int, seed: int, version: str) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    
    if version == "v1":
        a = rng.uniform(0.0, 1.0, size=n_samples)
        b = rng.uniform(0.0, 1.0, size=n_samples)
        c = rng.uniform(0.0, 1.0, size=n_samples)
        d = rng.uniform(0.0, 1.0, size=n_samples)
        e = rng.uniform(0.0, 1.0, size=n_samples)
        f = rng.uniform(0.0, 1.0, size=n_samples)
        g = rng.uniform(0.0, 1.0, size=n_samples)
    else:
        a = rng.uniform(0.25, 1.0, size=n_samples)
        b = rng.uniform(0.0, 1.0, size=n_samples)
        c = rng.uniform(0.0, 0.75, size=n_samples)
        d = rng.uniform(0.0, 0.75, size=n_samples)
        e = rng.uniform(0.0, 1.0, size=n_samples)
        f = rng.uniform(0.0, 1.0, size=n_samples)
        g = rng.uniform(0.25, 1.0, size=n_samples)
        
    h = rng.integers(0, 2, size=n_samples)
    
    pending_samples = np.round(a * 180.0).astype(int)
    a_norm = pending_samples / 180.0
    
    test_complexity = 1.0 + b * 9.0
    b_norm = (test_complexity - 1.0) / 9.0
    
    analyzer_availability = 40.0 + c * 60.0
    c_norm = (analyzer_availability - 40.0) / 60.0
    
    staff_on_duty = np.round(2.0 + d * 10.0).astype(int)
    d_norm = (staff_on_duty - 2.0) / 10.0
    
    reagent_stock = 10.0 + e * 90.0
    e_norm = (reagent_stock - 10.0) / 90.0
    
    promised_turnaround = 30.0 + f * 210.0
    f_norm = (promised_turnaround - 30.0) / 210.0
    
    recent_downtime = g * 90.0
    g_norm = recent_downtime / 90.0
    
    urgent_batch = h.astype(int)
    h_norm = urgent_batch.astype(float)
    
    risk_score = (
        0.18 * a_norm +
        0.14 * b_norm +
        0.13 * (1.0 - c_norm) +
        0.10 * (1.0 - d_norm) +
        0.07 * (1.0 - e_norm) +
        0.15 * (1.0 - f_norm) +
        0.09 * g_norm +
        0.05 * h_norm +
        0.15 * a_norm * (1.0 - c_norm)
    )
    
    noise = rng.normal(0.0, 0.09, size=n_samples)
    deadline_missed = ((risk_score + noise) >= 0.53).astype(int)
    
    record_id = [f"REC_{version.upper()}_{i+1:04d}" for i in range(n_samples)]
    
    df = pd.DataFrame({
        "record_id": record_id,
        "pending_samples": pending_samples,
        "test_complexity": test_complexity,
        "analyzer_availability": analyzer_availability,
        "staff_on_duty": staff_on_duty,
        "reagent_stock": reagent_stock,
        "promised_turnaround": promised_turnaround,
        "recent_downtime": recent_downtime,
        "urgent_batch": urgent_batch,
        "deadline_missed": deadline_missed
    })
    return df

def main():
    os.makedirs("data/raw", exist_ok=True)
    os.makedirs("data/splits", exist_ok=True)
    
    df_v1 = generate_dataset(800, seed=42, version="v1")
    df_v2 = generate_dataset(400, seed=43, version="v2")
    
    df_v1.to_csv("data/raw/lab_turnaround_v1.csv", index=False)
    df_v2.to_csv("data/raw/lab_turnaround_v2.csv", index=False)
    
    train_v1, temp_v1 = train_test_split(df_v1, test_size=0.40, random_state=21)
    val_v1, test_v1 = train_test_split(temp_v1, test_size=0.50, random_state=21)
    
    train_v1.to_csv("data/splits/v1_train.csv", index=False)
    val_v1.to_csv("data/splits/v1_val.csv", index=False)
    test_v1.to_csv("data/splits/v1_test.csv", index=False)
    
    train_v2, temp_v2 = train_test_split(df_v2, test_size=0.40, random_state=21)
    val_v2, test_v2 = train_test_split(temp_v2, test_size=0.50, random_state=21)
    
    train_v2.to_csv("data/splits/v2_train.csv", index=False)
    val_v2.to_csv("data/splits/v2_val.csv", index=False)
    test_v2.to_csv("data/splits/v2_test.csv", index=False)

if __name__ == "__main__":
    main()
