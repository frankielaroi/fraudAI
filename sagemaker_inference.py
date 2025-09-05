"""
SageMaker inference script for Ghana Fraud Detection & Money Laundering System.
Provides real-time fraud scoring and regulatory compliance checks.
"""

import os
import sys
import json
import pandas as pd
import numpy as np
import joblib
import traceback
from datetime import datetime
from typing import Dict, List, Any, Optional
import logging

# SageMaker inference imports
import torch  # Required even if not using PyTorch directly
from sagemaker_inference import encoder, decoder, default_inference_handler

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.ml import GhanaMLFraudDetector
from src.rules import GhanaFraudRules
from src.ghana_utils import GhanaDataEnricher, GhanaValidator, GhanaRegulatoryReporter

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GhanaFraudInferenceHandler:
    """SageMaker inference handler for Ghana fraud detection."""
    
    def __init__(self):
        self.model = None
        self.rules_engine = None
        self.data_enricher = None
        self.validator = None
        self.reporter = None
        self.feature_columns = []
        self.model_metadata = {}
        
    def model_fn(self, model_dir: str):
        """Load the model artifacts."""
        logger.info(f"Loading Ghana fraud detection model from {model_dir}")
        
        try:
            # Initialize components
            self.ml_detector = GhanaMLFraudDetector()
            self.rules_engine = GhanaFraudRules()
            self.data_enricher = GhanaDataEnricher()
            self.validator = GhanaValidator()
            self.reporter = GhanaRegulatoryReporter()
            
            # Load trained ML models
            self.ml_detector.load_models(model_dir)
            
            # Load model metadata
            metadata_path = os.path.join(model_dir, 'model_metadata.json')
            if os.path.exists(metadata_path):
                with open(metadata_path, 'r') as f:
                    self.model_metadata = json.load(f)
            
            # Load rules configuration
            rules_config_path = os.path.join(model_dir, 'rules_config.json')
            if os.path.exists(rules_config_path):
                with open(rules_config_path, 'r') as f:
                    rules_config = json.load(f)
                    self.rules_engine.config = rules_config
            
            logger.info("Model loaded successfully")
            return self
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            logger.error(traceback.format_exc())
            raise
    
    def input_fn(self, request_body, request_content_type='application/json'):
        """Parse input data."""
        logger.info(f"Processing input with content type: {request_content_type}")
        
        try:
            if request_content_type == 'application/json':
                input_data = json.loads(request_body)
                
                # Handle both single transaction and batch of transactions
                if isinstance(input_data, dict):
                    # Single transaction
                    df = pd.DataFrame([input_data])
                elif isinstance(input_data, list):
                    # Batch of transactions
                    df = pd.DataFrame(input_data)
                else:
                    raise ValueError("Input must be a dictionary or list of dictionaries")
                
                return df
                
            elif request_content_type == 'text/csv':
                from io import StringIO
                df = pd.read_csv(StringIO(request_body))
                return df
            
            else:
                raise ValueError(f"Unsupported content type: {request_content_type}")
                
        except Exception as e:
            logger.error(f"Error parsing input: {e}")
            raise ValueError(f"Error parsing input: {str(e)}")
    
    def predict_fn(self, input_data, model):
        """Run fraud detection on input data."""
        logger.info(f"Running fraud detection on {len(input_data)} transactions")
        
        try:
            df = input_data.copy()
            
            # 1. Data validation
            df = self._validate_input_data(df)
            
            # 2. Data enrichment
            df = self._enrich_transaction_data(df)
            
            # 3. Apply rules engine
            df = self.rules_engine.apply_all_rules(df)
            
            # 4. Feature engineering
            df = self.ml_detector.engineer_features(df)
            
            # 5. ML predictions
            df = self._apply_ml_predictions(df)
            
            # 6. Generate final fraud assessment
            results = self._generate_fraud_assessment(df)
            
            logger.info(f"Fraud detection completed for {len(df)} transactions")
            return results
            
        except Exception as e:
            logger.error(f"Error during prediction: {e}")
            logger.error(traceback.format_exc())
            raise
    
    def _validate_input_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Validate and clean input transaction data."""
        
        # Required fields
        required_fields = ['amount', 'timestamp', 'customer_id']
        missing_fields = [field for field in required_fields if field not in df.columns]
        
        if missing_fields:
            raise ValueError(f"Missing required fields: {missing_fields}")
        
        # Data type conversion
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        
        # Basic validation
        invalid_rows = df['amount'].isna() | (df['amount'] <= 0) | df['timestamp'].isna()
        if invalid_rows.any():
            logger.warning(f"Removing {invalid_rows.sum()} invalid transactions")
            df = df[~invalid_rows].copy()
        
        # Fill missing optional fields
        optional_fields = {
            'channel': 'unknown',
            'location': 'unknown',
            'customer_name': 'unknown',
            'ghana_card_id': '',
            'country': 'Ghana'
        }
        
        for field, default_value in optional_fields.items():
            if field not in df.columns:
                df[field] = default_value
        
        return df
    
    def _enrich_transaction_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Enrich transaction data with Ghana-specific information."""
        
        # Location enrichment
        df = self.data_enricher.enrich_location_data(df)
        
        # Temporal enrichment
        df = self.data_enricher.add_temporal_features(df)
        
        # Ghana Card validation
        if 'ghana_card_id' in df.columns:
            ghana_card_validation = df['ghana_card_id'].apply(
                lambda x: self.validator.validate_ghana_card(x) if x else {'is_valid': False}
            )
            
            df['ghana_card_valid'] = [result['is_valid'] for result in ghana_card_validation]
            df['estimated_birth_year'] = [result.get('birth_year', None) for result in ghana_card_validation]
        
        # Phone number validation (if available)
        if 'phone_number' in df.columns:
            phone_validation = df['phone_number'].apply(
                lambda x: self.validator.validate_ghana_phone(x) if x else {'is_valid': False, 'operator': 'unknown'}
            )
            
            df['phone_valid'] = [result['is_valid'] for result in phone_validation]
            df['mobile_operator'] = [result.get('operator', 'unknown') for result in phone_validation]
        
        return df
    
    def _apply_ml_predictions(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply ML models for fraud prediction."""
        
        try:
            # Anomaly detection
            if 'anomaly' in self.ml_detector.models:
                numeric_features = self.ml_detector._get_numeric_features(df)
                if numeric_features:
                    df, _ = self.ml_detector.detect_anomalies_advanced(df, numeric_features)
            
            # Fraud probability prediction
            if 'loaded' in self.ml_detector.models and 'random_forest' in self.ml_detector.models['loaded']:
                df = self.ml_detector.predict_fraud_probability(df, 'random_forest')
            
            # Clustering (for pattern analysis)
            if 'clustering' in self.ml_detector.models:
                numeric_features = self.ml_detector._get_numeric_features(df)
                if numeric_features:
                    df, _ = self.ml_detector.cluster_transactions_advanced(df, numeric_features)
        
        except Exception as e:
            logger.warning(f"ML prediction error: {e}")
            # Continue with rules-based results if ML fails
            df['fraud_probability'] = df.get('risk_score_normalized', 0) / 100
            df['fraud_prediction'] = df['fraud_probability'] > 0.7
        
        return df
    
    def _generate_fraud_assessment(self, df: pd.DataFrame) -> List[Dict[str, Any]]:
        """Generate comprehensive fraud assessment for each transaction."""
        
        results = []
        
        for idx, row in df.iterrows():
            
            # Basic transaction info
            assessment = {
                'transaction_id': row.get('transaction_id', f'TXN_{idx}'),
                'timestamp': row.get('timestamp', '').isoformat() if pd.notna(row.get('timestamp')) else '',
                'amount': float(row.get('amount', 0)),
                'customer_id': row.get('customer_id', ''),
                
                # Risk assessment
                'fraud_probability': float(row.get('fraud_probability', 0)),
                'fraud_prediction': bool(row.get('fraud_prediction', False)),
                'risk_score': float(row.get('risk_score_normalized', 0)),
                'risk_category': row.get('risk_category', 'Low'),
                
                # Rule flags
                'regulatory_flags': {
                    'str_ctr_required': bool(row.get('str_ctr_flag', False)),
                    'structuring_pattern': bool(row.get('structuring_flag', False)),
                    'velocity_violation': bool(row.get('velocity_flag', False)),
                    'sanctions_match': bool(row.get('sanctions_flag', False)),
                    'pep_match': bool(row.get('pep_flag', False))
                },
                
                # Ghana-specific flags
                'ghana_flags': {
                    'high_risk_region': bool(row.get('high_risk_region_flag', False)),
                    'border_location': bool(row.get('border_town_flag', False)),
                    'mining_area': bool(row.get('mining_area_flag', False)),
                    'mobile_money_risk': bool(row.get('sim_swap_risk', False)),
                    'ghana_card_invalid': not bool(row.get('ghana_card_valid', True))
                },
                
                # Recommendations
                'recommendations': self._generate_recommendations(row),
                
                # Compliance requirements
                'compliance': {
                    'str_required': bool(row.get('str_ctr_flag', False)) or float(row.get('risk_score_normalized', 0)) > 80,
                    'edd_required': bool(row.get('edd_required', False)),
                    'enhanced_monitoring': float(row.get('risk_score_normalized', 0)) > 60,
                    'block_transaction': bool(row.get('sanctions_flag', False))
                }
            }
            
            results.append(assessment)
        
        return results
    
    def _generate_recommendations(self, row: pd.Series) -> List[str]:
        """Generate actionable recommendations based on risk assessment."""
        
        recommendations = []
        
        # High-priority recommendations
        if row.get('sanctions_flag', False):
            recommendations.append("URGENT: Block transaction - Sanctions list match detected")
        
        if row.get('str_ctr_flag', False):
            recommendations.append("Submit STR/CTR report to FIC within 24 hours")
        
        if row.get('structuring_flag', False):
            recommendations.append("Investigate for potential structuring - Review customer's recent transaction history")
        
        # Medium-priority recommendations  
        if row.get('velocity_flag', False):
            recommendations.append("Review transaction velocity - Unusual pattern detected")
        
        if row.get('pep_flag', False):
            recommendations.append("Apply Enhanced Due Diligence (EDD) procedures")
        
        if row.get('sim_swap_risk', False):
            recommendations.append("Verify customer identity - Possible SIM swap detected")
        
        # Ghana-specific recommendations
        if row.get('border_town_flag', False):
            recommendations.append("Enhanced scrutiny required - Border region transaction")
        
        if row.get('mining_area_flag', False):
            recommendations.append("Cash intensity analysis recommended - Mining area transaction")
        
        if not row.get('ghana_card_valid', True):
            recommendations.append("Verify Ghana Card details - Invalid format detected")
        
        # Risk-based recommendations
        risk_score = row.get('risk_score_normalized', 0)
        if risk_score > 80:
            recommendations.append("High risk transaction - Consider manual review")
        elif risk_score > 60:
            recommendations.append("Medium risk transaction - Monitor for patterns")
        
        # Default recommendation for clean transactions
        if not recommendations:
            recommendations.append("Transaction appears normal - Standard monitoring")
        
        return recommendations
    
    def output_fn(self, prediction, accept='application/json'):
        """Format prediction output."""
        
        try:
            if accept == 'application/json':
                # Add metadata to response
                response = {
                    'model_version': self.model_metadata.get('version', '1.0'),
                    'prediction_timestamp': datetime.now().isoformat(),
                    'ghana_regulatory_compliant': True,
                    'results': prediction
                }
                return json.dumps(response, default=str)
            
            elif accept == 'text/csv':
                # Flatten results for CSV output
                flattened_results = []
                for result in prediction:
                    flat_result = {
                        'transaction_id': result['transaction_id'],
                        'fraud_probability': result['fraud_probability'],
                        'risk_score': result['risk_score'],
                        'risk_category': result['risk_category'],
                        'str_required': result['compliance']['str_required'],
                        'block_transaction': result['compliance']['block_transaction']
                    }
                    flattened_results.append(flat_result)
                
                df_output = pd.DataFrame(flattened_results)
                return df_output.to_csv(index=False)
            
            else:
                raise ValueError(f"Unsupported accept type: {accept}")
                
        except Exception as e:
            logger.error(f"Error formatting output: {e}")
            return json.dumps({"error": str(e)})

# Initialize global inference handler
inference_handler = GhanaFraudInferenceHandler()

# SageMaker inference functions
def model_fn(model_dir):
    """SageMaker model loading function."""
    return inference_handler.model_fn(model_dir)

def input_fn(request_body, request_content_type):
    """SageMaker input parsing function."""
    return inference_handler.input_fn(request_body, request_content_type)

def predict_fn(input_data, model):
    """SageMaker prediction function."""
    return inference_handler.predict_fn(input_data, model)

def output_fn(prediction, accept):
    """SageMaker output formatting function."""
    return inference_handler.output_fn(prediction, accept)

# Health check endpoint
def ping():
    """Health check for SageMaker endpoint."""
    try:
        if inference_handler.ml_detector and inference_handler.rules_engine:
            return "Ghana Fraud Detection Model is healthy", 200
        else:
            return "Model not loaded", 503
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return f"Health check failed: {str(e)}", 503

if __name__ == "__main__":
    # For local testing
    print("Ghana Fraud Detection Inference Handler")
    print("This script is designed to run in SageMaker inference environment")
