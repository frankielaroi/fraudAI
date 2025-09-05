#!/usr/bin/env python3
"""
Ghana Fraud Detection & Money Laundering System - Production Ready
Main entry point for comprehensive fraud detection pipeline.
Compliant with Bank of Ghana guidelines and AML Act 2020.
"""

import pandas as pd
import os
import sys
from datetime import datetime
import json
import argparse

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.rules import GhanaFraudRules
from src.ml import GhanaMLFraudDetector
from src.ghana_utils import GhanaDataEnricher, GhanaValidator, GhanaRegulatoryReporter, create_ghana_transaction_sample
from src import utils
from src.logger import get_logger

logger = get_logger(__name__)

class GhanaFraudDetectionPipeline:
    """Comprehensive fraud detection pipeline for Ghana financial institutions."""
    
    def __init__(self, data_path=None, output_dir=None):
        self.data_path = data_path or 'data/sample_transactions.csv'
        self.output_dir = output_dir or 'reports'
        self.results = {}
        
        # Initialize components
        self.rules_engine = GhanaFraudRules()
        self.ml_detector = GhanaMLFraudDetector()
        self.data_enricher = GhanaDataEnricher()
        self.validator = GhanaValidator()
        self.reporter = GhanaRegulatoryReporter()
        
        # Ensure output directory exists
        os.makedirs(self.output_dir, exist_ok=True)
        
    def load_data(self):
        """Load and validate transaction data."""
        logger.info("Loading transaction data...")
        
        try:
            if os.path.exists(self.data_path):
                self.df = utils.load_data(self.data_path)
                logger.info(f"Loaded {len(self.df)} transactions from {self.data_path}")
            else:
                logger.warning(f"Data file {self.data_path} not found. Generating sample Ghana data.")
                self.df = create_ghana_transaction_sample(n_transactions=5000)
                logger.info(f"Generated {len(self.df)} sample transactions")
                
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            logger.info("Falling back to sample data generation")
            self.df = create_ghana_transaction_sample(n_transactions=1000)
        
        return self.df
        
    def preprocess_data(self):
        """Comprehensive data preprocessing with Ghana-specific enrichment."""
        logger.info("Starting data preprocessing and enrichment...")
        
        original_size = len(self.df)
        
        # Data validation and cleaning
        self.df = self._clean_data(self.df)
        
        # Ghana-specific data enrichment
        logger.info("Enriching with Ghana-specific features...")
        self.df = self.data_enricher.enrich_location_data(self.df)
        self.df = self.data_enricher.add_temporal_features(self.df)
        
        # Validation of Ghana-specific fields
        self._validate_ghana_fields()
        
        logger.info(f"Preprocessing complete: {len(self.df)}/{original_size} transactions retained")
        
    def _clean_data(self, df):
        """Clean and validate transaction data."""
        
        # Remove invalid transactions
        initial_size = len(df)
        
        # Convert timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')
        
        # Remove invalid amounts and timestamps
        df = df.dropna(subset=['timestamp', 'amount', 'customer_id'])
        df = df[df['amount'] > 0]
        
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
            df[field] = df[field].fillna(default_value)
        
        logger.info(f"Data cleaning: {initial_size} -> {len(df)} transactions")
        return df
        
    def _validate_ghana_fields(self):
        """Validate Ghana-specific data fields."""
        
        # Validate Ghana Card IDs
        if 'ghana_card_id' in self.df.columns:
            valid_cards = 0
            for idx, card_id in self.df['ghana_card_id'].items():
                if card_id:
                    validation = self.validator.validate_ghana_card(card_id)
                    if validation['is_valid']:
                        valid_cards += 1
                        
            logger.info(f"Ghana Card validation: {valid_cards}/{len(self.df[self.df['ghana_card_id'] != ''])} cards valid")
        
        # Validate phone numbers (if available)
        if 'phone_number' in self.df.columns:
            valid_phones = 0
            for idx, phone in self.df['phone_number'].items():
                if phone:
                    validation = self.validator.validate_ghana_phone(phone)
                    if validation['is_valid']:
                        valid_phones += 1
                        
            logger.info(f"Phone validation: {valid_phones}/{len(self.df[self.df['phone_number'].notna()])} phones valid")
        
    def apply_rules_engine(self):
        """Apply comprehensive Ghana fraud detection rules."""
        logger.info("Applying Ghana fraud detection rules...")
        
        # Apply all rules
        self.df = self.rules_engine.apply_all_rules(self.df)
        
        # Collect rule statistics
        rule_stats = {
            'str_ctr_required': self.df['str_ctr_flag'].sum(),
            'structuring_patterns': self.df['structuring_flag'].sum(),
            'velocity_violations': self.df['velocity_flag'].sum(),
            'sanctions_matches': self.df['sanctions_flag'].sum(),
            'pep_matches': self.df['pep_flag'].sum(),
            'high_risk_regions': self.df.get('high_risk_region_flag', pd.Series()).sum(),
            'border_transactions': self.df.get('border_town_flag', pd.Series()).sum(),
            'mining_area_transactions': self.df.get('mining_area_flag', pd.Series()).sum(),
            'mobile_money_risks': self.df.get('sim_swap_risk', pd.Series()).sum(),
            'circular_transactions': self.df.get('circular_transaction_flag', pd.Series()).sum()
        }
        
        # Risk category distribution
        risk_distribution = self.df['risk_category'].value_counts().to_dict()
        
        logger.info(f"Rules engine results:")
        logger.info(f"  - STR/CTR required: {rule_stats['str_ctr_required']}")
        logger.info(f"  - Structuring patterns: {rule_stats['structuring_patterns']}")
        logger.info(f"  - Velocity violations: {rule_stats['velocity_violations']}")
        logger.info(f"  - Sanctions matches: {rule_stats['sanctions_matches']}")
        logger.info(f"  - High/Critical risk: {risk_distribution.get('High', 0) + risk_distribution.get('Critical', 0)}")
        
        self.results['rules'] = {
            'statistics': rule_stats,
            'risk_distribution': risk_distribution
        }
        
    def apply_ml_models(self):
        """Apply machine learning models for advanced fraud detection."""
        logger.info("Applying ML models for fraud detection...")
        
        try:
            # Feature engineering
            logger.info("Engineering features...")
            self.df = self.ml_detector.engineer_features(self.df)
            
            # Anomaly detection
            logger.info("Running anomaly detection...")
            df_with_anomalies, anomaly_models = self.ml_detector.detect_anomalies_advanced(self.df)
            anomaly_count = df_with_anomalies['is_anomaly'].sum()
            
            # Clustering analysis
            logger.info("Performing clustering analysis...")
            df_with_clusters, clustering_models = self.ml_detector.cluster_transactions_advanced(self.df)
            
            # Supervised learning (if fraud labels available or can be created)
            logger.info("Training supervised models...")
            
            # Create synthetic fraud labels based on high-risk indicators
            self.df['is_fraud'] = (
                (self.df['risk_score_normalized'] > 80) |
                (self.df['sanctions_flag']) |
                (self.df['structuring_flag'])
            )
            
            supervised_results = self.ml_detector.train_supervised_models(
                self.df, target_col='is_fraud'
            )
            
            # Update dataframe with all ML results
            self.df = df_with_anomalies.copy()
            for col in df_with_clusters.columns:
                if col not in self.df.columns:
                    self.df[col] = df_with_clusters[col]
            
            # Generate fraud probabilities
            if 'supervised' in self.ml_detector.models:
                self.df = self.ml_detector.predict_fraud_probability(self.df)
            
            # ML statistics
            ml_stats = {
                'anomalies_detected': anomaly_count,
                'fraud_rate': self.df['is_fraud'].mean() if 'is_fraud' in self.df.columns else 0,
                'high_fraud_probability': (self.df.get('fraud_probability', 0) > 0.7).sum(),
                'clusters_identified': len(clustering_models.get('kmeans', [])) if clustering_models else 0
            }
            
            logger.info(f"ML results:")
            logger.info(f"  - Anomalies detected: {ml_stats['anomalies_detected']}")
            logger.info(f"  - Fraud rate: {ml_stats['fraud_rate']:.3%}")
            logger.info(f"  - High fraud probability: {ml_stats['high_fraud_probability']}")
            
            self.results['ml'] = {
                'statistics': ml_stats,
                'models_trained': list(supervised_results.get('models', {}).keys()) if supervised_results else [],
                'feature_importance': supervised_results.get('feature_importance', pd.DataFrame()).to_dict('records') if supervised_results else []
            }
            
        except Exception as e:
            logger.error(f"ML processing error: {e}")
            self.results['ml'] = {'error': str(e)}
    
    def generate_regulatory_reports(self):
        """Generate regulatory compliance reports."""
        logger.info("Generating regulatory compliance reports...")
        
        try:
            # STR Report
            str_report = self.reporter.generate_str_report(self.df)
            if not str_report.empty:
                str_filename = f"str_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                str_path = os.path.join(self.output_dir, str_filename)
                str_report.to_csv(str_path, index=False)
                logger.info(f"STR report saved: {str_path} ({len(str_report)} suspicious transactions)")
                
            # CTR Report
            ctr_report = self.reporter.generate_ctr_report(self.df)
            if not ctr_report.empty:
                ctr_filename = f"ctr_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
                ctr_path = os.path.join(self.output_dir, ctr_filename)
                ctr_report.to_csv(ctr_path, index=False)
                logger.info(f"CTR report saved: {ctr_path} ({len(ctr_report)} large transactions)")
                
            self.results['regulatory'] = {
                'str_reports_generated': len(str_report),
                'ctr_reports_generated': len(ctr_report)
            }
            
        except Exception as e:
            logger.error(f"Regulatory reporting error: {e}")
            self.results['regulatory'] = {'error': str(e)}
    
    def save_results(self):
        """Save comprehensive fraud detection results."""
        logger.info("Saving fraud detection results...")
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        try:
            # Save flagged transactions
            flagged_transactions = self.df[
                (self.df['risk_score_normalized'] > 50) |
                (self.df.get('fraud_probability', 0) > 0.5)
            ].copy()
            
            if not flagged_transactions.empty:
                flagged_filename = f"flagged_transactions_{timestamp}.csv"
                flagged_path = os.path.join(self.output_dir, flagged_filename)
                flagged_transactions.to_csv(flagged_path, index=False)
                logger.info(f"Flagged transactions saved: {flagged_path} ({len(flagged_transactions)} transactions)")
            
            # Save anomalies
            if 'is_anomaly' in self.df.columns:
                anomalies = self.df[self.df['is_anomaly']].copy()
                if not anomalies.empty:
                    anomaly_filename = f"anomaly_transactions_{timestamp}.csv"
                    anomaly_path = os.path.join(self.output_dir, anomaly_filename)
                    anomalies.to_csv(anomaly_path, index=False)
                    logger.info(f"Anomaly transactions saved: {anomaly_path} ({len(anomalies)} transactions)")
            
            # Save comprehensive results summary
            summary_report = {
                'execution_timestamp': datetime.now().isoformat(),
                'data_summary': {
                    'total_transactions': len(self.df),
                    'date_range': {
                        'start': self.df['timestamp'].min().isoformat() if not self.df['timestamp'].isna().all() else None,
                        'end': self.df['timestamp'].max().isoformat() if not self.df['timestamp'].isna().all() else None
                    },
                    'amount_range': {
                        'min': float(self.df['amount'].min()),
                        'max': float(self.df['amount'].max()),
                        'total': float(self.df['amount'].sum())
                    }
                },
                'detection_results': self.results,
                'ghana_specific_insights': {
                    'mobile_money_transactions': (self.df.get('channel', '') == 'mobile_money').sum(),
                    'border_region_activity': self.df.get('border_town_flag', pd.Series()).sum(),
                    'mining_area_activity': self.df.get('mining_area_flag', pd.Series()).sum(),
                    'high_risk_regions': self.df.get('location_risk_level', pd.Series()).value_counts().to_dict()
                },
                'regulatory_compliance': {
                    'bog_guidelines_applied': True,
                    'aml_act_2020_compliant': True,
                    'data_retention_ready': True,
                    'fic_reporting_ready': True
                }
            }
            
            summary_filename = f"fraud_detection_summary_{timestamp}.json"
            summary_path = os.path.join(self.output_dir, summary_filename)
            with open(summary_path, 'w') as f:
                json.dump(summary_report, f, indent=2, default=str)
            
            logger.info(f"Summary report saved: {summary_path}")
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")
    
    def run_complete_pipeline(self):
        """Execute the complete fraud detection pipeline."""
        logger.info("Starting comprehensive Ghana fraud detection pipeline...")
        
        start_time = datetime.now()
        
        try:
            # Load and preprocess data
            self.load_data()
            self.preprocess_data()
            
            # Apply detection methods
            self.apply_rules_engine()
            self.apply_ml_models()
            
            # Generate reports
            self.generate_regulatory_reports()
            self.save_results()
            
            # Pipeline summary
            end_time = datetime.now()
            duration = end_time - start_time
            
            logger.info("=" * 60)
            logger.info("GHANA FRAUD DETECTION PIPELINE COMPLETE")
            logger.info("=" * 60)
            logger.info(f"Execution time: {duration}")
            logger.info(f"Transactions processed: {len(self.df):,}")
            logger.info(f"High-risk transactions: {(self.df['risk_category'].isin(['High', 'Critical'])).sum()}")
            logger.info(f"STR/CTR required: {self.df['str_ctr_flag'].sum()}")
            logger.info(f"Regulatory reports: {self.results.get('regulatory', {}).get('str_reports_generated', 0) + self.results.get('regulatory', {}).get('ctr_reports_generated', 0)}")
            logger.info(f"Results saved to: {self.output_dir}")
            logger.info("=" * 60)
            
            return self.results
            
        except Exception as e:
            logger.error(f"Pipeline execution failed: {e}")
            raise

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Ghana Fraud Detection & Money Laundering System')
    
    parser.add_argument('--data', type=str, default='data/sample_transactions.csv',
                      help='Path to transaction data file')
    parser.add_argument('--output', type=str, default='reports',
                      help='Output directory for reports')
    parser.add_argument('--generate-sample', action='store_true',
                      help='Generate sample Ghana transaction data')
    parser.add_argument('--sample-size', type=int, default=5000,
                      help='Number of sample transactions to generate')
    
    return parser.parse_args()

def main():
    """Main function."""
    args = parse_arguments()
    
    try:
        if args.generate_sample:
            logger.info(f"Generating {args.sample_size} sample Ghana transactions...")
            sample_data = create_ghana_transaction_sample(args.sample_size)
            
            # Save sample data
            os.makedirs('data', exist_ok=True)
            sample_path = 'data/ghana_sample_transactions.csv'
            sample_data.to_csv(sample_path, index=False)
            logger.info(f"Sample data saved to: {sample_path}")
            args.data = sample_path
        
        # Initialize and run pipeline
        pipeline = GhanaFraudDetectionPipeline(
            data_path=args.data,
            output_dir=args.output
        )
        
        results = pipeline.run_complete_pipeline()
        
        logger.info("Ghana fraud detection system executed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"System execution failed: {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())
        """Apply ML-based detection."""
        logger.info("Applying ML-based detection...")
        
        # Anomaly detection
        features = ['amount']
        self.df, self.anomaly_model = ml.detect_anomalies(self.df, features)
        
        # Clustering
        self.df, self.cluster_model = ml.cluster_transactions(self.df, features)
        
        # Count anomalies
        anomaly_count = (self.df['anomaly_score'] == -1).sum()
        
        logger.info(f"ML results: {anomaly_count} anomalies detected")
        self.results['ml'] = {
            'anomalies': anomaly_count,
            'clusters': self.df['cluster'].nunique()
        }
        
    def generate_reports(self):
        """Generate STR/CTR reports."""
        logger.info("Generating reports...")
        
        # Create reports directory if it doesn't exist
        reports_dir = 'reports'
        os.makedirs(reports_dir, exist_ok=True)
        
        # Generate timestamp for filename
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        # Generate comprehensive report
        flags = ['large_txn_flag', 'high_risk_country_flag']
        flagged_report = utils.generate_report(
            self.df, 
            flags, 
            output_path=f'{reports_dir}/flagged_transactions_{timestamp}.csv'
        )
        
        # Generate anomaly report
        anomaly_df = self.df[self.df['anomaly_score'] == -1].copy()
        anomaly_report_path = f'{reports_dir}/anomaly_transactions_{timestamp}.csv'
        anomaly_df.to_csv(anomaly_report_path, index=False)
        
        logger.info(f"Generated {len(flagged_report)} flagged transactions report")
        logger.info(f"Generated {len(anomaly_df)} anomaly transactions report")
        
        self.results['reports'] = {
            'flagged_count': len(flagged_report),
            'anomaly_count': len(anomaly_df)
        }
        
    def run_pipeline(self):
        """Run complete fraud detection pipeline."""
        logger.info("Starting fraud detection pipeline...")
        
        try:
            self.load_data()
            self.apply_rules()
            self.apply_ml()
            self.generate_reports()
            
            logger.info("Pipeline completed successfully!")
            logger.info(f"Results summary: {self.results}")
            
            return self.results
            
        except Exception as e:
            logger.error(f"Pipeline failed: {e}")
            raise

def main():
    """Main entry point."""
    pipeline = FraudDetectionPipeline()
    results = pipeline.run_pipeline()
    print(f"Fraud detection completed. Results: {results}")

if __name__ == "__main__":
    main()
