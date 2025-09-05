import pandas as pd
import sys
import os

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src import rules

def test_flag_large_transactions():
    df = pd.DataFrame({'amount': [1000, 25000]})
    df = rules.flag_large_transactions(df, threshold=20000)
    assert df['large_txn_flag'].tolist() == [False, True]

def test_flag_high_risk_country():
    df = pd.DataFrame({'country': ['Ghana', 'CountryA']})
    df = rules.flag_high_risk_country(df, countries=['CountryA'])
    assert df['high_risk_country_flag'].tolist() == [False, True]

if __name__ == "__main__":
    test_flag_large_transactions()
    test_flag_high_risk_country()
    print("All rules tests passed.")
