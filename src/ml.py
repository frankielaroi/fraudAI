"""
Advanced ML models for fraud and money laundering detection in Ghana.
Implements hybrid approach with multiple algorithms for comprehensive detection.
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest, RandomForestClassifier, GradientBoostingClassifier
from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.decomposition import PCA
import networkx as nx
import yaml
import os
import joblib
from typing import Dict, List, Tuple, Optional, Any
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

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

class GhanaMLFraudDetector:
    """Advanced ML-based fraud detection system for Ghana financial institutions."""
    
    def __init__(self, config_path=None):
        self.config = load_config(config_path)
        self.models = {}
        self.scalers = {}
        self.feature_columns = []
        
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create comprehensive feature set for Ghana fraud detection."""
        logger.info("Engineering features for Ghana fraud detection...")
        
        df_features = df.copy()
        
        # Ensure timestamp is datetime
        df_features['timestamp'] = pd.to_datetime(df_features['timestamp'])
        
        # Temporal features
        df_features['hour'] = df_features['timestamp'].dt.hour
        df_features['day_of_week'] = df_features['timestamp'].dt.dayofweek
        df_features['day_of_month'] = df_features['timestamp'].dt.day
        df_features['month'] = df_features['timestamp'].dt.month
        df_features['is_weekend'] = (df_features['day_of_week'] >= 5).astype(int)
        df_features['is_night'] = ((df_features['hour'] <= 6) | (df_features['hour'] >= 22)).astype(int)
        
        # Ghana-specific temporal patterns
        df_features['is_market_day'] = (df_features['day_of_week'] == 5).astype(int)  # Saturday is market day
        df_features['is_payday'] = (df_features['day_of_month'].isin([25, 26, 27, 28, 29, 30])).astype(int)
        
        # Amount-based features
        df_features['amount_log'] = np.log1p(df_features['amount'])
        df_features['amount_sqrt'] = np.sqrt(df_features['amount'])
        df_features['is_round_amount'] = (df_features['amount'] % 100 == 0).astype(int)
        df_features['is_very_round_amount'] = (df_features['amount'] % 1000 == 0).astype(int)
        
        # Velocity features (if customer_id exists)
        if 'customer_id' in df_features.columns:
            df_features = self._add_velocity_features(df_features)
            
        # Behavioral features
        df_features = self._add_behavioral_features(df_features)
        
        # Channel and location features
        if 'channel' in df_features.columns:
            df_features = self._add_channel_features(df_features)
            
        if 'location' in df_features.columns:
            df_features = self._add_location_features(df_features)
            
        # Network features
        if 'sender_id' in df_features.columns and 'receiver_id' in df_features.columns:
            df_features = self._add_network_features(df_features)
        
        logger.info(f"Feature engineering complete. Created {len(df_features.columns)} features.")
        return df_features
        
    def _add_velocity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add transaction velocity features."""
        df_sorted = df.sort_values(['customer_id', 'timestamp'])
        
        # Rolling windows for velocity calculation
        windows = ['1H', '24H', '7D', '30D']
        
        for window in windows:
            window_suffix = window.replace('H', 'h').replace('D', 'd')
            
            # Transaction count
            df_sorted[f'txn_count_{window_suffix}'] = df_sorted.groupby('customer_id')['timestamp'].transform(
                lambda x: x.rolling(window).count()
            )
            
            # Amount sum
            df_sorted[f'amount_sum_{window_suffix}'] = df_sorted.groupby('customer_id')['amount'].transform(
                lambda x: x.rolling(window).sum()
            )
            
            # Amount mean
            df_sorted[f'amount_mean_{window_suffix}'] = df_sorted.groupby('customer_id')['amount'].transform(
                lambda x: x.rolling(window).mean()
            )
            
            # Amount std
            df_sorted[f'amount_std_{window_suffix}'] = df_sorted.groupby('customer_id')['amount'].transform(
                lambda x: x.rolling(window).std()
            ).fillna(0)
        
        # Time since last transaction
        df_sorted['time_since_last_txn'] = df_sorted.groupby('customer_id')['timestamp'].diff().dt.total_seconds() / 3600
        df_sorted['time_since_last_txn'] = df_sorted['time_since_last_txn'].fillna(0)
        
        return df_sorted
        
    def _add_behavioral_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add behavioral analysis features."""
        
        if 'customer_id' in df.columns:
            # Customer historical patterns
            customer_stats = df.groupby('customer_id').agg({
                'amount': ['mean', 'std', 'min', 'max', 'count'],
                'hour': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.mean(),
                'day_of_week': lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else x.mean()
            }).round(2)
            
            customer_stats.columns = [f'customer_{col[0]}_{col[1]}' if col[1] else f'customer_{col[0]}' 
                                    for col in customer_stats.columns]
            
            # Merge back to main dataframe
            df = df.merge(customer_stats, left_on='customer_id', right_index=True, how='left')
            
            # Deviation from normal behavior
            df['amount_zscore'] = (df['amount'] - df['customer_amount_mean']) / (df['customer_amount_std'] + 1e-6)
            df['hour_deviation'] = np.abs(df['hour'] - df['customer_hour'])
            df['day_deviation'] = np.abs(df['day_of_week'] - df['customer_day_of_week'])
            
        # Channel switching patterns
        if 'channel' in df.columns and 'customer_id' in df.columns:
            customer_channels = df.groupby('customer_id')['channel'].nunique().reset_index()
            customer_channels.columns = ['customer_id', 'channel_diversity']
            df = df.merge(customer_channels, on='customer_id', how='left')
            
        return df
        
    def _add_channel_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add channel-specific features."""
        
        # Encode channels
        le_channel = LabelEncoder()
        df['channel_encoded'] = le_channel.fit_transform(df['channel'].fillna('unknown'))
        
        # Channel risk scores (based on Ghana context)
        channel_risk_scores = {
            'mobile_money': 0.6,
            'atm': 0.4,
            'pos': 0.3,
            'online': 0.5,
            'branch': 0.2,
            'agent': 0.7
        }
        
        df['channel_risk_score'] = df['channel'].map(
            lambda x: channel_risk_scores.get(x.lower() if isinstance(x, str) else 'unknown', 0.5)
        )
        
        return df
        
    def _add_location_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add location-based risk features."""
        
        # Ghana-specific location risks
        high_risk_locations = self.config.get('ghana_risk_indicators', {}).get('border_towns', [])
        mining_areas = self.config.get('ghana_risk_indicators', {}).get('mining_areas', [])
        
        df['is_border_location'] = df['location'].isin(high_risk_locations).astype(int)
        df['is_mining_area'] = df['location'].isin(mining_areas).astype(int)
        
        # Location diversity for customers
        if 'customer_id' in df.columns:
            location_diversity = df.groupby('customer_id')['location'].nunique().reset_index()
            location_diversity.columns = ['customer_id', 'location_diversity']
            df = df.merge(location_diversity, on='customer_id', how='left')
            
        return df
        
    def _add_network_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add transaction network features."""
        
        # Create transaction network
        G = nx.from_pandas_edgelist(
            df, source='sender_id', target='receiver_id', 
            edge_attr=['amount', 'timestamp'], create_using=nx.DiGraph()
        )
        
        # Calculate centrality measures
        try:
            pagerank = nx.pagerank(G, weight='amount')
            betweenness = nx.betweenness_centrality(G, weight='amount')
            in_degree = dict(G.in_degree())
            out_degree = dict(G.out_degree())
            
            # Add to dataframe
            df['sender_pagerank'] = df['sender_id'].map(pagerank).fillna(0)
            df['receiver_pagerank'] = df['receiver_id'].map(pagerank).fillna(0)
            df['sender_betweenness'] = df['sender_id'].map(betweenness).fillna(0)
            df['receiver_betweenness'] = df['receiver_id'].map(betweenness).fillna(0)
            df['sender_in_degree'] = df['sender_id'].map(in_degree).fillna(0)
            df['sender_out_degree'] = df['sender_id'].map(out_degree).fillna(0)
            df['receiver_in_degree'] = df['receiver_id'].map(in_degree).fillna(0)
            df['receiver_out_degree'] = df['receiver_id'].map(out_degree).fillna(0)
            
        except Exception as e:
            logger.warning(f"Network analysis failed: {e}")
            # Add zero columns if network analysis fails
            network_cols = ['sender_pagerank', 'receiver_pagerank', 'sender_betweenness', 
                          'receiver_betweenness', 'sender_in_degree', 'sender_out_degree',
                          'receiver_in_degree', 'receiver_out_degree']
            for col in network_cols:
                df[col] = 0
        
        return df

    def detect_anomalies_advanced(self, df: pd.DataFrame, features: List[str] = None) -> Tuple[pd.DataFrame, Dict]:
        """Advanced anomaly detection using multiple algorithms."""
        
        if features is None:
            features = self._get_numeric_features(df)
        
        logger.info(f"Running advanced anomaly detection on {len(features)} features")
        
        X = df[features].fillna(0)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['anomaly'] = scaler
        
        models = {}
        
        # 1. Isolation Forest
        contamination = self.config['ml']['anomaly']['contamination']
        iso_forest = IsolationForest(contamination=contamination, random_state=42)
        df['isolation_forest_score'] = iso_forest.fit_predict(X_scaled)
        models['isolation_forest'] = iso_forest
        
        # 2. Local Outlier Factor
        from sklearn.neighbors import LocalOutlierFactor
        lof = LocalOutlierFactor(contamination=contamination)
        df['lof_score'] = lof.fit_predict(X_scaled)
        
        # 3. One-Class SVM
        from sklearn.svm import OneClassSVM
        svm = OneClassSVM(gamma='scale', nu=contamination)
        df['svm_score'] = svm.fit_predict(X_scaled)
        models['one_class_svm'] = svm
        
        # 4. Autoencoder-based anomaly detection (simplified)
        try:
            from sklearn.neural_network import MLPRegressor
            autoencoder = MLPRegressor(hidden_layer_sizes=(64, 32, 64), max_iter=100, random_state=42)
            autoencoder.fit(X_scaled, X_scaled)
            X_reconstructed = autoencoder.predict(X_scaled)
            reconstruction_error = np.mean(np.square(X_scaled - X_reconstructed), axis=1)
            
            # Flag top percentile as anomalies
            threshold = np.percentile(reconstruction_error, (1 - contamination) * 100)
            df['autoencoder_score'] = np.where(reconstruction_error > threshold, -1, 1)
            models['autoencoder'] = autoencoder
            
        except Exception as e:
            logger.warning(f"Autoencoder training failed: {e}")
            df['autoencoder_score'] = 1
        
        # Ensemble anomaly score
        anomaly_columns = ['isolation_forest_score', 'lof_score', 'svm_score', 'autoencoder_score']
        df['ensemble_anomaly_score'] = df[anomaly_columns].sum(axis=1)
        df['is_anomaly'] = df['ensemble_anomaly_score'] <= -2  # At least 2 models agree
        
        anomaly_count = df['is_anomaly'].sum()
        logger.info(f"Detected {anomaly_count} anomalies using ensemble method")
        
        self.models['anomaly'] = models
        return df, models

    def cluster_transactions_advanced(self, df: pd.DataFrame, features: List[str] = None) -> Tuple[pd.DataFrame, Dict]:
        """Advanced clustering for fraud pattern detection."""
        
        if features is None:
            features = self._get_numeric_features(df)
            
        logger.info(f"Running advanced clustering on {len(features)} features")
        
        X = df[features].fillna(0)
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        self.scalers['clustering'] = scaler
        
        models = {}
        
        # 1. K-Means clustering
        n_clusters = self.config['ml']['clustering']['n_clusters']
        kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        df['kmeans_cluster'] = kmeans.fit_predict(X_scaled)
        models['kmeans'] = kmeans
        
        # 2. DBSCAN for density-based clustering
        dbscan = DBSCAN(eps=0.5, min_samples=5)
        df['dbscan_cluster'] = dbscan.fit_predict(X_scaled)
        models['dbscan'] = dbscan
        
        # 3. Gaussian Mixture Model
        from sklearn.mixture import GaussianMixture
        gmm = GaussianMixture(n_components=n_clusters, random_state=42)
        df['gmm_cluster'] = gmm.fit_predict(X_scaled)
        df['gmm_probability'] = gmm.predict_proba(X_scaled).max(axis=1)
        models['gmm'] = gmm
        
        # Cluster analysis
        for cluster_col in ['kmeans_cluster', 'dbscan_cluster', 'gmm_cluster']:
            cluster_stats = df.groupby(cluster_col).agg({
                'amount': ['mean', 'std', 'count'],
                'risk_score_normalized': 'mean'
            }).round(2)
            
            logger.info(f"{cluster_col} statistics:")
            logger.info(cluster_stats)
        
        self.models['clustering'] = models
        return df, models

    def train_supervised_models(self, df: pd.DataFrame, target_col: str = 'is_fraud', 
                              features: List[str] = None) -> Dict:
        """Train supervised ML models for fraud classification."""
        
        if target_col not in df.columns:
            logger.warning(f"Target column {target_col} not found. Creating synthetic labels.")
            # Create synthetic labels based on risk score
            df[target_col] = (df.get('risk_score_normalized', 0) > 80).astype(int)
        
        if features is None:
            features = self._get_numeric_features(df, exclude=[target_col])
        
        logger.info(f"Training supervised models on {len(features)} features")
        
        X = df[features].fillna(0)
        y = df[target_col]
        
        # Handle class imbalance
        fraud_rate = y.mean()
        logger.info(f"Fraud rate: {fraud_rate:.3f}")
        
        if fraud_rate < 0.01 or fraud_rate > 0.99:
            logger.warning("Extreme class imbalance detected. Results may be unreliable.")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        self.scalers['supervised'] = scaler
        
        models = {}
        
        # 1. Random Forest
        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced')
        rf.fit(X_train, y_train)  # RF doesn't need scaling
        models['random_forest'] = rf
        
        # 2. Gradient Boosting
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=6, random_state=42)
        gb.fit(X_train, y_train)
        models['gradient_boosting'] = gb
        
        # 3. Neural Network
        nn_config = self.config['ml']['neural_network']
        mlp = MLPClassifier(
            hidden_layer_sizes=tuple(nn_config['hidden_layers']),
            learning_rate_init=nn_config['learning_rate'],
            max_iter=nn_config['epochs'],
            random_state=42
        )
        mlp.fit(X_train_scaled, y_train)
        models['neural_network'] = mlp
        
        # 4. Logistic Regression (interpretable baseline)
        from sklearn.linear_model import LogisticRegression
        lr = LogisticRegression(random_state=42, class_weight='balanced', max_iter=1000)
        lr.fit(X_train_scaled, y_train)
        models['logistic_regression'] = lr
        
        # Evaluate models
        results = {}
        for name, model in models.items():
            if name in ['random_forest', 'gradient_boosting']:
                X_test_eval = X_test
            else:
                X_test_eval = X_test_scaled
                
            y_pred = model.predict(X_test_eval)
            y_pred_proba = model.predict_proba(X_test_eval)[:, 1]
            
            results[name] = {
                'accuracy': (y_pred == y_test).mean(),
                'auc_score': roc_auc_score(y_test, y_pred_proba) if len(np.unique(y_test)) > 1 else 0,
                'classification_report': classification_report(y_test, y_pred)
            }
            
            logger.info(f"{name} - Accuracy: {results[name]['accuracy']:.3f}, AUC: {results[name]['auc_score']:.3f}")
        
        # Feature importance (from Random Forest)
        feature_importance = pd.DataFrame({
            'feature': features,
            'importance': models['random_forest'].feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info("Top 10 most important features:")
        logger.info(feature_importance.head(10))
        
        self.models['supervised'] = models
        self.feature_columns = features
        
        return {
            'models': models,
            'results': results,
            'feature_importance': feature_importance,
            'scaler': scaler
        }

    def predict_fraud_probability(self, df: pd.DataFrame, model_name: str = 'random_forest') -> pd.DataFrame:
        """Predict fraud probability using trained model."""
        
        if 'supervised' not in self.models or model_name not in self.models['supervised']:
            raise ValueError(f"Model {model_name} not found. Please train models first.")
        
        model = self.models['supervised'][model_name]
        
        # Ensure features are present
        missing_features = set(self.feature_columns) - set(df.columns)
        if missing_features:
            logger.warning(f"Missing features: {missing_features}. Adding with zero values.")
            for feature in missing_features:
                df[feature] = 0
        
        X = df[self.feature_columns].fillna(0)
        
        # Scale if needed
        if model_name in ['neural_network', 'logistic_regression']:
            X = self.scalers['supervised'].transform(X)
        
        # Predict
        df['fraud_probability'] = model.predict_proba(X)[:, 1]
        df['fraud_prediction'] = model.predict(X)
        
        return df

    def _get_numeric_features(self, df: pd.DataFrame, exclude: List[str] = None) -> List[str]:
        """Get list of numeric features for ML models."""
        
        exclude = exclude or []
        exclude.extend(['timestamp', 'customer_id', 'sender_id', 'receiver_id', 'transaction_id', 
                       'customer_name', 'location', 'channel', 'country'])
        
        numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Remove excluded columns
        features = [col for col in numeric_columns if col not in exclude]
        
        # Remove columns with too many missing values
        features = [col for col in features if df[col].notna().sum() > len(df) * 0.5]
        
        return features

    def save_models(self, model_dir: str):
        """Save all trained models and scalers."""
        os.makedirs(model_dir, exist_ok=True)
        
        # Save models
        for model_type, models in self.models.items():
            if isinstance(models, dict):
                for model_name, model in models.items():
                    joblib.dump(model, os.path.join(model_dir, f"{model_type}_{model_name}.pkl"))
            else:
                joblib.dump(models, os.path.join(model_dir, f"{model_type}.pkl"))
        
        # Save scalers
        for scaler_name, scaler in self.scalers.items():
            joblib.dump(scaler, os.path.join(model_dir, f"scaler_{scaler_name}.pkl"))
        
        # Save feature columns
        joblib.dump(self.feature_columns, os.path.join(model_dir, "feature_columns.pkl"))
        
        logger.info(f"Models saved to {model_dir}")

    def load_models(self, model_dir: str):
        """Load trained models and scalers."""
        
        try:
            # Load feature columns
            self.feature_columns = joblib.load(os.path.join(model_dir, "feature_columns.pkl"))
            
            # Load models (simplified for main models)
            model_files = {
                'random_forest': 'supervised_random_forest.pkl',
                'isolation_forest': 'anomaly_isolation_forest.pkl',
                'kmeans': 'clustering_kmeans.pkl'
            }
            
            loaded_models = {}
            for model_name, filename in model_files.items():
                filepath = os.path.join(model_dir, filename)
                if os.path.exists(filepath):
                    loaded_models[model_name] = joblib.load(filepath)
            
            self.models['loaded'] = loaded_models
            
            # Load scalers
            scaler_files = ['scaler_supervised.pkl', 'scaler_anomaly.pkl', 'scaler_clustering.pkl']
            for scaler_file in scaler_files:
                filepath = os.path.join(model_dir, scaler_file)
                if os.path.exists(filepath):
                    scaler_name = scaler_file.replace('scaler_', '').replace('.pkl', '')
                    self.scalers[scaler_name] = joblib.load(filepath)
            
            logger.info(f"Models loaded from {model_dir}")
            
        except Exception as e:
            logger.error(f"Failed to load models: {e}")
            raise

# Backward compatibility functions
def detect_anomalies(df, features, contamination=None):
    """Legacy function - use GhanaMLFraudDetector.detect_anomalies_advanced instead."""
    detector = GhanaMLFraudDetector()
    df_result, _ = detector.detect_anomalies_advanced(df, features)
    return df_result, detector.models.get('anomaly', {}).get('isolation_forest')

def cluster_transactions(df, features, n_clusters=None):
    """Legacy function - use GhanaMLFraudDetector.cluster_transactions_advanced instead."""
    detector = GhanaMLFraudDetector()
    df_result, _ = detector.cluster_transactions_advanced(df, features)
    return df_result, detector.models.get('clustering', {}).get('kmeans')
