import pandas as pd
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import ml

def test_detect_anomalies():
    df = pd.DataFrame({'amount': [1000, 25000, 15000, 22000, 8000]})
    df, model = ml.detect_anomalies(df, features=['amount'], contamination=0.2)
    assert 'anomaly_score' in df.columns
    assert set(df['anomaly_score'].unique()).issubset({-1, 1})

def test_cluster_transactions():
    df = pd.DataFrame({'amount': [1000, 25000, 15000, 22000, 8000]})
    df, kmeans = ml.cluster_transactions(df, features=['amount'], n_clusters=2)
    assert 'cluster' in df.columns
    assert df['cluster'].nunique() == 2

if __name__ == "__main__":
    test_detect_anomalies()
    test_cluster_transactions()
    print("All ML tests passed.")
