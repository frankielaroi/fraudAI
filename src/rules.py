
"""
Ghana-specific fraud and money laundering detection rules.
Compliant with Bank of Ghana guidelines and AML Act 2020 (Act 1044).
"""

import pandas as pd
import numpy as np
import yaml
import os
from datetime import datetime, timedelta
import re
from typing import Dict, List, Optional, Tuple
from .logger import get_logger

logger = get_logger(__name__)

def load_config(path=None):
    """Load configuration from YAML file."""
    if path is None:
        # Try multiple possible paths
        possible_paths = [
            os.path.join(os.path.dirname(__file__), 'config.yaml'),
            'src/config.yaml',
            'config.yaml'
        ]
        path = None
        for p in possible_paths:
            if os.path.exists(p):
                path = p
                break
        if path is None:
            logger.warning("Config file not found, using defaults")
            return {
                'thresholds': {'large_transaction': 20000},
                'high_risk_countries': ['CountryA', 'CountryB'],
                'ml': {
                    'anomaly': {'contamination': 0.01},
                    'clustering': {'n_clusters': 5}
                }
            }
    
    try:
        with open(path, 'r') as f:
            config = yaml.safe_load(f)
        logger.info(f"Loaded config from {path}")
        return config
    except Exception as e:
        logger.error(f"Failed to load config: {e}")
        raise

class GhanaFraudRules:
    """Comprehensive fraud detection rules for Ghana financial institutions."""
    
    def __init__(self, config_path=None):
        self.config = load_config(config_path)
        self.sanctions_list = self._load_sanctions_list()
        self.pep_list = self._load_pep_list()
        
    def _load_sanctions_list(self) -> List[str]:
        """Load sanctions and watchlist data."""
        # In production, this would load from external API or database
        return [
            "John Doe", "Jane Smith"  # Placeholder
        ]
        
    def _load_pep_list(self) -> List[str]:
        """Load Politically Exposed Persons list."""
        # In production, this would load from KYC database
        return [
            "Political Figure 1", "Political Figure 2"  # Placeholder
        ]

    def validate_ghana_card(self, ghana_card_id: str) -> bool:
        """Validate Ghana Card ID format."""
        if not ghana_card_id or len(ghana_card_id) != 10:
            return False
        
        # Ghana Card format: GHA-XXXXXXXXX-X
        pattern = r'^GHA-\d{9}-\d$'
        return bool(re.match(pattern, ghana_card_id))

    def flag_regulatory_thresholds(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag transactions exceeding regulatory thresholds (STR/CTR)."""
        threshold = self.config['thresholds']['large_transaction']
        df['str_ctr_flag'] = df['amount'] >= threshold
        df['regulatory_flag'] = df['str_ctr_flag']
        
        flagged_count = df['str_ctr_flag'].sum()
        logger.info(f"Flagged {flagged_count} transactions for STR/CTR reporting (threshold: GHS {threshold})")
        return df

    def flag_structuring_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect structuring (multiple transactions just below threshold)."""
        threshold = self.config['thresholds']['large_transaction']
        structuring_threshold = threshold * 0.9  # 90% of reporting threshold
        
        # Group by customer and day
        daily_totals = df.groupby(['customer_id', df['timestamp'].dt.date]).agg({
            'amount': ['sum', 'count'],
            'timestamp': 'first'
        }).reset_index()
        
        daily_totals.columns = ['customer_id', 'date', 'daily_amount', 'txn_count', 'first_txn_time']
        
        # Flag potential structuring
        structuring_conditions = (
            (daily_totals['daily_amount'] >= threshold) &  # Total exceeds threshold
            (daily_totals['txn_count'] >= 3) &  # Multiple transactions
            (df.groupby(['customer_id', df['timestamp'].dt.date])['amount'].max().values < structuring_threshold)  # Individual txns below threshold
        )
        
        structuring_customers = daily_totals[structuring_conditions]['customer_id'].unique()
        df['structuring_flag'] = df['customer_id'].isin(structuring_customers)
        
        logger.info(f"Flagged {len(structuring_customers)} customers for potential structuring")
        return df

    def flag_velocity_anomalies(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect unusual transaction velocity patterns."""
        config = self.config['thresholds']
        
        # Calculate rolling windows
        df_sorted = df.sort_values(['customer_id', 'timestamp'])
        
        # Hourly velocity
        df_sorted['hourly_count'] = df_sorted.groupby('customer_id')['timestamp'].transform(
            lambda x: x.rolling('1H').count()
        )
        df_sorted['hourly_amount'] = df_sorted.groupby('customer_id')['amount'].transform(
            lambda x: x.rolling('1H').sum()
        )
        
        # Daily velocity  
        df_sorted['daily_count'] = df_sorted.groupby('customer_id')['timestamp'].transform(
            lambda x: x.rolling('1D').count()
        )
        df_sorted['daily_amount'] = df_sorted.groupby('customer_id')['amount'].transform(
            lambda x: x.rolling('1D').sum()
        )
        
        # Flag velocity violations
        velocity_flags = (
            (df_sorted['hourly_count'] > config['hourly_transaction_count']) |
            (df_sorted['daily_count'] > config['daily_transaction_count']) |
            (df_sorted['hourly_amount'] > config['hourly_amount_limit']) |
            (df_sorted['daily_amount'] > config['daily_amount_limit'])
        )
        
        df_sorted['velocity_flag'] = velocity_flags
        
        flagged_count = velocity_flags.sum()
        logger.info(f"Flagged {flagged_count} transactions for velocity anomalies")
        
        return df_sorted

    def flag_mobile_money_risks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect mobile money specific fraud patterns."""
        if 'channel' not in df.columns:
            logger.warning("No channel column found, skipping mobile money checks")
            return df
            
        mobile_transactions = df[df['channel'].str.contains('mobile|momo', case=False, na=False)]
        
        if mobile_transactions.empty:
            logger.info("No mobile money transactions found")
            return df
            
        # SIM swap detection (rapid device changes)
        if 'device_id' in df.columns:
            device_changes = mobile_transactions.groupby('customer_id')['device_id'].nunique()
            frequent_device_changes = device_changes[device_changes > 3].index
            df.loc[df['customer_id'].isin(frequent_device_changes), 'sim_swap_risk'] = True
        
        # Agent fraud detection
        if 'agent_id' in df.columns:
            agent_volume = mobile_transactions.groupby('agent_id').agg({
                'amount': 'sum',
                'customer_id': 'nunique',
                'timestamp': 'count'
            })
            
            high_volume_agents = agent_volume[
                agent_volume['timestamp'] > self.config['mobile_money']['agent_risk_threshold']
            ].index
            
            df.loc[df['agent_id'].isin(high_volume_agents), 'agent_fraud_risk'] = True
        
        # Round amount patterns (often indicates fraud)
        round_amounts = mobile_transactions['amount'] % 100 == 0
        df.loc[mobile_transactions[round_amounts].index, 'round_amount_flag'] = True
        
        logger.info(f"Applied mobile money risk checks to {len(mobile_transactions)} transactions")
        return df

    def flag_geographic_risks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Flag transactions from high-risk geographic locations."""
        if 'location' not in df.columns and 'region' not in df.columns:
            logger.warning("No location data found, skipping geographic checks")
            return df
            
        config = self.config['ghana_risk_indicators']
        
        # High-risk regions
        if 'region' in df.columns:
            high_risk_regions = config['high_risk_regions']
            df['high_risk_region_flag'] = df['region'].isin(high_risk_regions)
        
        # Border town risks
        if 'location' in df.columns:
            border_towns = config['border_towns']
            df['border_town_flag'] = df['location'].isin(border_towns)
        
        # Mining area risks (high cash intensity)
        if 'location' in df.columns:
            mining_areas = config['mining_areas']
            df['mining_area_flag'] = df['location'].isin(mining_areas)
        
        logger.info("Applied geographic risk flagging")
        return df

    def flag_sanctions_and_pep(self, df: pd.DataFrame) -> pd.DataFrame:
        """Screen against sanctions lists and PEP databases."""
        if 'customer_name' not in df.columns:
            logger.warning("No customer name column found, skipping sanctions/PEP checks")
            return df
            
        # Sanctions screening
        df['sanctions_flag'] = df['customer_name'].isin(self.sanctions_list)
        
        # PEP screening
        df['pep_flag'] = df['customer_name'].isin(self.pep_list)
        
        # Enhanced due diligence flag
        df['edd_required'] = df['sanctions_flag'] | df['pep_flag']
        
        sanctions_hits = df['sanctions_flag'].sum()
        pep_hits = df['pep_flag'].sum()
        
        logger.info(f"Sanctions hits: {sanctions_hits}, PEP hits: {pep_hits}")
        return df

    def flag_unusual_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Detect unusual transaction patterns."""
        
        # Weekend/night transactions (higher risk)
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df['hour'] = df['timestamp'].dt.hour
        df['weekday'] = df['timestamp'].dt.weekday
        
        df['off_hours_flag'] = (
            (df['hour'] < 6) | (df['hour'] > 22) |  # Night hours
            (df['weekday'] >= 5)  # Weekends
        )
        
        # Round number bias
        df['round_number_flag'] = (df['amount'] % 1000 == 0) & (df['amount'] >= 5000)
        
        # Cross-border patterns
        if 'country' in df.columns:
            high_risk_countries = self.config['high_risk_countries']
            df['high_risk_country_flag'] = df['country'].isin(high_risk_countries)
        
        logger.info("Applied unusual pattern detection")
        return df

    def flag_network_analysis_risks(self, df: pd.DataFrame) -> pd.DataFrame:
        """Identify suspicious network patterns."""
        
        # Circular transaction patterns
        if 'sender_id' in df.columns and 'receiver_id' in df.columns:
            # Simple circular detection (A->B->A within short timeframe)
            df_sorted = df.sort_values('timestamp')
            
            potential_circles = []
            for _, row in df_sorted.iterrows():
                sender, receiver = row['sender_id'], row['receiver_id']
                
                # Look for reverse transaction within 24 hours
                time_window = row['timestamp'] + timedelta(hours=24)
                reverse_txns = df_sorted[
                    (df_sorted['sender_id'] == receiver) &
                    (df_sorted['receiver_id'] == sender) &
                    (df_sorted['timestamp'] >= row['timestamp']) &
                    (df_sorted['timestamp'] <= time_window)
                ]
                
                if not reverse_txns.empty:
                    potential_circles.extend([row.name] + reverse_txns.index.tolist())
            
            df['circular_transaction_flag'] = df.index.isin(potential_circles)
        
        logger.info("Applied network analysis risk detection")
        return df

    def generate_risk_score(self, df: pd.DataFrame) -> pd.DataFrame:
        """Generate composite risk score based on all flags."""
        
        # Define flag weights based on Ghana risk assessment
        flag_weights = {
            'str_ctr_flag': 10,
            'structuring_flag': 15,
            'velocity_flag': 12,
            'sanctions_flag': 20,
            'pep_flag': 8,
            'high_risk_country_flag': 10,
            'sim_swap_risk': 12,
            'agent_fraud_risk': 8,
            'circular_transaction_flag': 15,
            'off_hours_flag': 3,
            'round_number_flag': 2,
            'border_town_flag': 5,
            'mining_area_flag': 4
        }
        
        # Calculate weighted risk score
        df['risk_score'] = 0
        for flag, weight in flag_weights.items():
            if flag in df.columns:
                df['risk_score'] += df[flag].fillna(False).astype(int) * weight
        
        # Normalize to 0-100 scale
        max_possible_score = sum(flag_weights.values())
        df['risk_score_normalized'] = (df['risk_score'] / max_possible_score * 100).round(2)
        
        # Risk categories
        df['risk_category'] = pd.cut(
            df['risk_score_normalized'],
            bins=[0, 20, 50, 80, 100],
            labels=['Low', 'Medium', 'High', 'Critical'],
            include_lowest=True
        )
        
        logger.info("Generated composite risk scores")
        return df

    def apply_all_rules(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all fraud detection rules."""
        logger.info("Applying comprehensive Ghana fraud detection rules...")
        
        # Initialize flags
        flag_columns = [
            'str_ctr_flag', 'structuring_flag', 'velocity_flag', 'sanctions_flag',
            'pep_flag', 'high_risk_country_flag', 'sim_swap_risk', 'agent_fraud_risk',
            'circular_transaction_flag', 'off_hours_flag', 'round_number_flag',
            'border_town_flag', 'mining_area_flag', 'high_risk_region_flag'
        ]
        
        for col in flag_columns:
            if col not in df.columns:
                df[col] = False
        
        # Apply rules sequentially
        df = self.flag_regulatory_thresholds(df)
        df = self.flag_structuring_patterns(df)
        df = self.flag_velocity_anomalies(df)
        df = self.flag_mobile_money_risks(df)
        df = self.flag_geographic_risks(df)
        df = self.flag_sanctions_and_pep(df)
        df = self.flag_unusual_patterns(df)
        df = self.flag_network_analysis_risks(df)
        df = self.generate_risk_score(df)
        
        # Summary statistics
        high_risk_count = (df['risk_category'].isin(['High', 'Critical'])).sum()
        str_ctr_count = df['str_ctr_flag'].sum()
        
        logger.info(f"Rules engine complete: {high_risk_count} high/critical risk transactions, {str_ctr_count} STR/CTR reports required")
        
        return df

# Backward compatibility functions
def flag_large_transactions(df, threshold=None):
    """Legacy function - use GhanaFraudRules.flag_regulatory_thresholds instead."""
    rules_engine = GhanaFraudRules()
    return rules_engine.flag_regulatory_thresholds(df)

def flag_high_risk_country(df, countries=None):
    """Legacy function - use GhanaFraudRules.flag_unusual_patterns instead."""
    rules_engine = GhanaFraudRules()
    return rules_engine.flag_unusual_patterns(df)
