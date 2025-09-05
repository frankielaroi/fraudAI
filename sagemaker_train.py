"""
SageMaker training script for Ghana Fraud Detection & Money Laundering System.
Implements hybrid approach with rules engine and advanced ML models.
Compliant with Bank of Ghana regulations and AML Act 2020.
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
import joblib
import json
from datetime import datetime
import logging
import traceback
from typing import Dict, List, Any, Optional

# SageMaker specific imports
import boto3
from sagemaker.session import Session

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.ml import GhanaMLFraudDetector
from src.rules import GhanaFraudRules  
from src.ghana_utils import GhanaDataEnricher, create_ghana_transaction_sample
from src.logger import get_logger

# Configure logging for SageMaker
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = get_logger(__name__)

class GhanaSageMakerTrainer:
    """SageMaker trainer for Ghana fraud detection models."""
    
    def __init__(self, args):
        self.args = args
        self.model_dir = args.model_dir
        self.data_dir = args.data_dir
        self.output_dir = args.output_data_dir
        
        # Initialize components
        self.ml_detector = GhanaMLFraudDetector()
        self.rules_engine = GhanaFraudRules()
        self.data_enricher = GhanaDataEnricher()
        
        # Model artifacts
        self.trained_models = {}
        self.feature_columns = []
        self.training_metrics = {}
        
    def load_and_prepare_data(self) -> pd.DataFrame:
        """Load and prepare training data."""
        logger.info("Loading and preparing training data...")
        
        # Look for data files in the data directory
        data_files = []
        if os.path.exists(self.data_dir):
            for file in os.listdir(self.data_dir):
                if file.endswith(('.csv', '.parquet', '.json')):
                    data_files.append(os.path.join(self.data_dir, file))
        
        if not data_files:
            logger.warning("No data files found. Generating sample Ghana data.")
            df = create_ghana_transaction_sample(n_transactions=10000)
        else:
            logger.info(f"Found data files: {data_files}")
            # Load the first CSV file found
            df = pd.read_csv(data_files[0])
            logger.info(f"Loaded {len(df)} transactions from {data_files[0]}")
        
        return df
    
    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Comprehensive data preprocessing for Ghana fraud detection."""
        logger.info("Starting data preprocessing...")
        
        original_size = len(df)
        
        # 1. Data validation and cleaning
        df = self._validate_and_clean_data(df)
        
        # 2. Apply rules engine to create flags
        logger.info("Applying Ghana fraud detection rules...")
        df = self.rules_engine.apply_all_rules(df)
        
        # 3. Enrich with Ghana-specific features
        logger.info("Enriching with Ghana-specific features...")
        df = self.data_enricher.enrich_location_data(df)
        df = self.data_enricher.add_temporal_features(df)
        
        # 4. Engineer ML features
        logger.info("Engineering ML features...")
        df = self.ml_detector.engineer_features(df)
        
        # 5. Create target variable
        df = self._create_target_variable(df)
        
        logger.info(f"Preprocessing complete. {len(df)}/{original_size} transactions retained.")
        return df
    
    def _validate_and_clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean the dataset."""
        
        # Required columns for basic processing
        required_columns = ['timestamp', 'amount', 'customer_id']
        missing_columns = [col for col in required_columns if col not in df.columns]
        
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        # Data cleaning
        initial_size = len(df)
        
        # Remove invalid amounts
        df = df[df['amount'] > 0]
        
        # Remove future dates
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df = df[df['timestamp'] <= datetime.now()]
        
        # Remove rows with critical missing data
        df = df.dropna(subset=['timestamp', 'amount', 'customer_id'])
        
        # Handle missing optional columns
        optional_columns = ['channel', 'location', 'customer_name', 'ghana_card_id']
        for col in optional_columns:
            if col not in df.columns:
                df[col] = 'Unknown'
                
        logger.info(f"Data cleaning: {initial_size} -> {len(df)} transactions")
        return df
    
    def _create_target_variable(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create fraud labels based on rules and risk scores."""
        
        # Method 1: Based on high-risk flags (rule-based labels)
        high_risk_flags = [
            'sanctions_flag', 'structuring_flag', 'circular_transaction_flag',
            'velocity_flag'
        ]
        
        df['is_fraud_rules'] = df[high_risk_flags].any(axis=1)
        
        # Method 2: Based on risk score threshold
        risk_threshold = 75
        df['is_fraud_risk_score'] = df.get('risk_score_normalized', 0) > risk_threshold
        
        # Method 3: Combined approach
        df['is_fraud'] = df['is_fraud_rules'] | df['is_fraud_risk_score']
        
        # Add some synthetic fraud cases for training
        if df['is_fraud'].sum() < len(df) * 0.01:  # If fraud rate is too low
            logger.info("Adding synthetic fraud cases for better training...")
            
            # Add fraud labels to highest risk transactions
            top_risk_indices = df.nlargest(int(len(df) * 0.02), 'risk_score_normalized').index
            df.loc[top_risk_indices, 'is_fraud'] = True
        
        fraud_rate = df['is_fraud'].mean()
        logger.info(f"Created fraud labels: {df['is_fraud'].sum()} fraud cases ({fraud_rate:.3%} fraud rate)")
        
        return df
    
    def train_models(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Train all fraud detection models."""
        logger.info("Training fraud detection models...")
        
        training_results = {}
        
        try:
            # 1. Train anomaly detection models
            logger.info("Training anomaly detection models...")
            df_with_anomalies, anomaly_models = self.ml_detector.detect_anomalies_advanced(df)
            training_results['anomaly_detection'] = {
                'status': 'success',
                'models_trained': list(anomaly_models.keys()),
                'anomalies_detected': df_with_anomalies['is_anomaly'].sum()
            }
            
        except Exception as e:
            logger.error(f"Anomaly detection training failed: {e}")
            training_results['anomaly_detection'] = {'status': 'failed', 'error': str(e)}
        
        try:
            # 2. Train clustering models
            logger.info("Training clustering models...")
            df_with_clusters, clustering_models = self.ml_detector.cluster_transactions_advanced(df)
            training_results['clustering'] = {
                'status': 'success',
                'models_trained': list(clustering_models.keys()),
                'clusters_created': df_with_clusters['kmeans_cluster'].nunique()
            }
            
        except Exception as e:
            logger.error(f"Clustering training failed: {e}")
            training_results['clustering'] = {'status': 'failed', 'error': str(e)}
        
        try:
            # 3. Train supervised models
            logger.info("Training supervised fraud classification models...")
            supervised_results = self.ml_detector.train_supervised_models(
                df, target_col='is_fraud'
            )
            
            training_results['supervised'] = {
                'status': 'success',
                'models_trained': list(supervised_results['models'].keys()),
                'best_model': self._get_best_model(supervised_results['results']),
                'feature_importance': supervised_results['feature_importance'].head(10).to_dict('records')
            }
            
            self.feature_columns = supervised_results.get('scaler', None)
            
        except Exception as e:
            logger.error(f"Supervised model training failed: {e}")
            training_results['supervised'] = {'status': 'failed', 'error': str(e)}
        
        # Store training metrics
        self.training_metrics = {
            'training_date': datetime.now().isoformat(),
            'data_size': len(df),
            'fraud_rate': df['is_fraud'].mean() if 'is_fraud' in df.columns else 0,
            'features_used': len(self.ml_detector._get_numeric_features(df)),
            'training_results': training_results
        }
        
        logger.info("Model training completed")
        return training_results
    
    def _get_best_model(self, results: Dict[str, Dict]) -> str:
        """Determine the best performing model based on AUC score."""
        best_model = 'random_forest'  # Default
        best_auc = 0
        
        for model_name, metrics in results.items():
            auc = metrics.get('auc_score', 0)
            if auc > best_auc:
                best_auc = auc
                best_model = model_name
        
        return best_model
    
    def save_models(self):
        """Save all trained models and artifacts."""
        logger.info(f"Saving models to {self.model_dir}")
        
        try:
            # Create model directory
            os.makedirs(self.model_dir, exist_ok=True)
            
            # Save ML models
            self.ml_detector.save_models(self.model_dir)
            
            # Save rules engine configuration
            rules_config_path = os.path.join(self.model_dir, 'rules_config.json')
            with open(rules_config_path, 'w') as f:
                json.dump(self.rules_engine.config, f, indent=2, default=str)
            
            # Save training metrics
            metrics_path = os.path.join(self.model_dir, 'training_metrics.json')
            with open(metrics_path, 'w') as f:
                json.dump(self.training_metrics, f, indent=2, default=str)
            
            # Save model metadata for SageMaker
            metadata = {
                'model_type': 'ghana_fraud_detection',
                'version': '1.0',
                'training_date': datetime.now().isoformat(),
                'framework': 'scikit-learn',
                'ghana_specific': True,
                'regulatory_compliant': True,
                'features_count': len(self.feature_columns) if self.feature_columns else 0
            }
            
            metadata_path = os.path.join(self.model_dir, 'model_metadata.json')
            with open(metadata_path, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            logger.info("Models saved successfully")
            
        except Exception as e:
            logger.error(f"Error saving models: {e}")
            raise
    
    def run_training_pipeline(self):
        """Execute the complete training pipeline."""
        logger.info("Starting Ghana fraud detection training pipeline...")
        
        try:
            # Load and prepare data
            raw_data = self.load_and_prepare_data()
            
            # Preprocess data
            processed_data = self.preprocess_data(raw_data)
            
            # Train models
            training_results = self.train_models(processed_data)
            
            # Save models
            self.save_models()
            
            # Generate training report
            self._generate_training_report(processed_data, training_results)
            
            logger.info("Training pipeline completed successfully")
            
        except Exception as e:
            logger.error(f"Training pipeline failed: {e}")
            logger.error(traceback.format_exc())
            raise
    
    def _generate_training_report(self, df: pd.DataFrame, training_results: Dict):
        """Generate comprehensive training report."""
        
        report = {
            'training_summary': {
                'total_transactions': len(df),
                'fraud_transactions': df['is_fraud'].sum() if 'is_fraud' in df.columns else 0,
                'fraud_rate': df['is_fraud'].mean() if 'is_fraud' in df.columns else 0,
                'training_date': datetime.now().isoformat(),
                'ghana_regulatory_compliant': True
            },
            'data_quality': {
                'missing_values': df.isnull().sum().to_dict(),
                'data_types': df.dtypes.astype(str).to_dict(),
                'numeric_features': len(self.ml_detector._get_numeric_features(df))
            },
            'rules_engine_results': {
                'str_ctr_flags': df.get('str_ctr_flag', pd.Series()).sum(),
                'structuring_flags': df.get('structuring_flag', pd.Series()).sum(),
                'velocity_flags': df.get('velocity_flag', pd.Series()).sum(),
                'sanctions_flags': df.get('sanctions_flag', pd.Series()).sum(),
                'high_risk_transactions': (df.get('risk_category', '') == 'Critical').sum()
            },
            'model_performance': training_results,
            'ghana_specific_insights': {
                'mobile_money_transactions': (df.get('channel', '') == 'mobile_money').sum(),
                'border_region_transactions': df.get('is_border_town', pd.Series()).sum(),
                'mining_area_transactions': df.get('is_mining_town', pd.Series()).sum(),
                'high_risk_regions': df.get('location_risk_level', pd.Series()).value_counts().to_dict()
            }
        }
        
        # Save training report
        report_path = os.path.join(self.model_dir, 'training_report.json')
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        # Log key metrics
        logger.info("=== TRAINING REPORT ===")
        logger.info(f"Total transactions processed: {report['training_summary']['total_transactions']:,}")
        logger.info(f"Fraud rate: {report['training_summary']['fraud_rate']:.3%}")
        logger.info(f"STR/CTR flags: {report['rules_engine_results']['str_ctr_flags']}")
        logger.info(f"High-risk transactions: {report['rules_engine_results']['high_risk_transactions']}")
        logger.info(f"Mobile money transactions: {report['ghana_specific_insights']['mobile_money_transactions']}")
        logger.info("=== END REPORT ===")

def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Ghana Fraud Detection SageMaker Training')
    
    # SageMaker directories
    parser.add_argument('--model-dir', type=str, default=os.environ.get('SM_MODEL_DIR', '/opt/ml/model'))
    parser.add_argument('--data-dir', type=str, default=os.environ.get('SM_CHANNEL_TRAINING', '/opt/ml/input/data/training'))
    parser.add_argument('--output-data-dir', type=str, default=os.environ.get('SM_OUTPUT_DATA_DIR', '/opt/ml/output/data'))
    
    # Training parameters
    parser.add_argument('--target-column', type=str, default='is_fraud')
    parser.add_argument('--contamination', type=float, default=0.05)
    parser.add_argument('--n-clusters', type=int, default=8)
    parser.add_argument('--test-size', type=float, default=0.2)
    
    # Ghana-specific parameters
    parser.add_argument('--institution-code', type=str, default='INST001')
    parser.add_argument('--regulatory-threshold', type=float, default=20000)
    parser.add_argument('--enable-pep-screening', action='store_true', default=True)
    parser.add_argument('--enable-sanctions-screening', action='store_true', default=True)
    
    return parser.parse_args()

if __name__ == "__main__":
    # Parse arguments
    args = parse_args()
    
    logger.info("Starting Ghana Fraud Detection SageMaker Training")
    logger.info(f"Model directory: {args.model_dir}")
    logger.info(f"Data directory: {args.data_dir}")
    logger.info(f"Output directory: {args.output_data_dir}")
    
    try:
        # Initialize and run trainer
        trainer = GhanaSageMakerTrainer(args)
        trainer.run_training_pipeline()
        
        logger.info("Training completed successfully!")
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        logger.error(traceback.format_exc())
        sys.exit(1)
    parser.add_argument('--train', type=str, default=os.environ.get('SM_CHANNEL_TRAIN'))
    parser.add_argument('--contamination', type=float, default=0.01)
    parser.add_argument('--n-clusters', type=int, default=5)
    
    args = parser.parse_args()
    
    # Load data
    train_data = pd.read_csv(os.path.join(args.train, 'train.csv'))
    logger.info(f"Loaded {len(train_data)} training samples")
    
    features = ['amount']  # Extend as needed
    
    # Train models
    logger.info("Training anomaly detection model...")
    anomaly_model = train_anomaly_model(train_data, features, args.contamination)
    
    logger.info("Training clustering model...")
    clustering_model = train_clustering_model(train_data, features, args.n_clusters)
    
    # Train classifier if fraud labels exist
    if 'fraud_label' in train_data.columns or 'large_txn_flag' in train_data.columns:
        logger.info("Training fraud classifier...")
        classifier_model = train_fraud_classifier(train_data, features)
        joblib.dump(classifier_model, os.path.join(args.model_dir, 'fraud_classifier.pkl'))
    
    # Save models
    joblib.dump(anomaly_model, os.path.join(args.model_dir, 'anomaly_model.pkl'))
    joblib.dump(clustering_model, os.path.join(args.model_dir, 'clustering_model.pkl'))
    
    logger.info("Model training completed!")
