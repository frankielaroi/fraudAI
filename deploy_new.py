"""
AWS SageMaker deployment script for Ghana Fraud Detection & Money Laundering System.
Handles model training, deployment, and endpoint management.
"""

import boto3
import sagemaker
from sagemaker.sklearn.estimator import SKLearn
from sagemaker.sklearn.model import SKLearnModel
from sagemaker import get_execution_role
import os
import json
import argparse
from datetime import datetime
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class GhanaSageMakerDeployer:
    """SageMaker deployment manager for Ghana fraud detection system."""
    
    def __init__(self, role=None, region='us-east-1'):
        self.session = sagemaker.Session()
        self.region = region
        self.role = role or get_execution_role()
        self.bucket = self.session.default_bucket()
        
        # Model configuration
        self.model_name = 'ghana-fraud-detection'
        self.endpoint_name = f'{self.model_name}-endpoint'
        self.timestamp = datetime.now().strftime('%Y-%m-%d-%H-%M-%S')
        
        logger.info(f"Initialized SageMaker deployer")
        logger.info(f"Region: {self.region}")
        logger.info(f"Role: {self.role}")
        logger.info(f"Bucket: {self.bucket}")
    
    def create_training_job(self, 
                           data_location=None, 
                           instance_type='ml.m5.large',
                           instance_count=1,
                           hyperparameters=None):
        """Create and run SageMaker training job."""
        
        logger.info("Creating SageMaker training job...")
        
        # Default hyperparameters for Ghana fraud detection
        if hyperparameters is None:
            hyperparameters = {
                'target-column': 'is_fraud',
                'contamination': '0.05',
                'n-clusters': '8',
                'test-size': '0.2',
                'institution-code': 'GHANA_BANK_001',
                'regulatory-threshold': '20000',
                'enable-pep-screening': 'true',
                'enable-sanctions-screening': 'true'
            }
        
        # Create SKLearn estimator
        estimator = SKLearn(
            entry_point='sagemaker_train.py',
            source_dir='.',
            role=self.role,
            instance_type=instance_type,
            instance_count=instance_count,
            framework_version='0.23-1',
            py_version='py3',
            hyperparameters=hyperparameters,
            output_path=f's3://{self.bucket}/{self.model_name}/output',
            code_location=f's3://{self.bucket}/{self.model_name}/code'
        )
        
        # Training data location
        if data_location is None:
            # Use sample data if no specific location provided
            data_location = f's3://{self.bucket}/{self.model_name}/data/training'
            logger.info(f"No data location provided. Using: {data_location}")
        
        # Start training
        job_name = f'{self.model_name}-training-{self.timestamp}'
        logger.info(f"Starting training job: {job_name}")
        
        try:
            estimator.fit(
                inputs={'training': data_location},
                job_name=job_name,
                wait=False  # Set to True if you want to wait for completion
            )
            
            logger.info(f"Training job started successfully: {job_name}")
            return estimator, job_name
            
        except Exception as e:
            logger.error(f"Failed to start training job: {e}")
            raise
    
    def wait_for_training(self, estimator, timeout=3600):
        """Wait for training job to complete."""
        logger.info("Waiting for training job to complete...")
        
        try:
            estimator.latest_training_job.wait(logs='All')
            logger.info("Training job completed successfully!")
            return True
            
        except Exception as e:
            logger.error(f"Training job failed: {e}")
            return False
    
    def create_model(self, estimator, model_name=None):
        """Create SageMaker model from trained estimator."""
        
        if model_name is None:
            model_name = f'{self.model_name}-{self.timestamp}'
        
        logger.info(f"Creating SageMaker model: {model_name}")
        
        try:
            # Create model
            model = estimator.create_model(
                name=model_name,
                role=self.role,
                entry_point='sagemaker_inference.py',
                source_dir='.'
            )
            
            logger.info(f"Model created successfully: {model_name}")
            return model, model_name
            
        except Exception as e:
            logger.error(f"Failed to create model: {e}")
            raise
    
    def deploy_endpoint(self, 
                       model, 
                       instance_type='ml.m5.large',
                       initial_instance_count=1,
                       endpoint_name=None):
        """Deploy model to SageMaker endpoint."""
        
        if endpoint_name is None:
            endpoint_name = f'{self.endpoint_name}-{self.timestamp}'
        
        logger.info(f"Deploying endpoint: {endpoint_name}")
        logger.info(f"Instance type: {instance_type}")
        logger.info(f"Instance count: {initial_instance_count}")
        
        try:
            # Deploy endpoint
            predictor = model.deploy(
                initial_instance_count=initial_instance_count,
                instance_type=instance_type,
                endpoint_name=endpoint_name
            )
            
            logger.info(f"Endpoint deployed successfully: {endpoint_name}")
            return predictor, endpoint_name
            
        except Exception as e:
            logger.error(f"Failed to deploy endpoint: {e}")
            raise
    
    def test_endpoint(self, predictor, test_data=None):
        """Test the deployed endpoint with sample data."""
        
        logger.info("Testing endpoint with sample data...")
        
        if test_data is None:
            # Create sample Ghana transaction data
            test_data = [
                {
                    "transaction_id": "TEST_001",
                    "timestamp": "2024-01-15T10:30:00",
                    "amount": 25000.0,
                    "customer_id": "CUST_12345",
                    "channel": "mobile_money",
                    "location": "Accra",
                    "customer_name": "Test Customer",
                    "ghana_card_id": "GHA123456789"
                },
                {
                    "transaction_id": "TEST_002", 
                    "timestamp": "2024-01-15T14:15:00",
                    "amount": 500.0,
                    "customer_id": "CUST_67890",
                    "channel": "atm",
                    "location": "Kumasi",
                    "customer_name": "Another Customer",
                    "ghana_card_id": "GHA987654321"
                }
            ]
        
        try:
            # Make prediction
            response = predictor.predict(test_data)
            
            logger.info("Endpoint test successful!")
            logger.info(f"Sample response: {json.dumps(response, indent=2)}")
            
            return response
            
        except Exception as e:
            logger.error(f"Endpoint test failed: {e}")
            raise
    
    def upload_sample_data(self):
        """Upload sample training data to S3."""
        
        logger.info("Uploading sample training data to S3...")
        
        try:
            # Generate sample data
            from src.ghana_utils import create_ghana_transaction_sample
            sample_data = create_ghana_transaction_sample(n_transactions=10000)
            
            # Save locally first
            os.makedirs('temp', exist_ok=True)
            local_path = 'temp/training_data.csv'
            sample_data.to_csv(local_path, index=False)
            
            # Upload to S3
            s3_path = f'{self.model_name}/data/training/training_data.csv'
            s3_uri = f's3://{self.bucket}/{s3_path}'
            
            boto3.client('s3').upload_file(
                local_path, 
                self.bucket, 
                s3_path
            )
            
            logger.info(f"Sample data uploaded to: {s3_uri}")
            
            # Cleanup
            os.remove(local_path)
            os.rmdir('temp')
            
            return f's3://{self.bucket}/{self.model_name}/data/training'
            
        except Exception as e:
            logger.error(f"Failed to upload sample data: {e}")
            raise
    
    def delete_endpoint(self, endpoint_name):
        """Delete SageMaker endpoint to save costs."""
        
        logger.info(f"Deleting endpoint: {endpoint_name}")
        
        try:
            sagemaker_client = boto3.client('sagemaker')
            sagemaker_client.delete_endpoint(EndpointName=endpoint_name)
            
            logger.info(f"Endpoint deletion initiated: {endpoint_name}")
            
        except Exception as e:
            logger.error(f"Failed to delete endpoint: {e}")
    
    def list_endpoints(self):
        """List all active endpoints."""
        
        try:
            sagemaker_client = boto3.client('sagemaker')
            response = sagemaker_client.list_endpoints(
                NameContains=self.model_name
            )
            
            endpoints = response.get('Endpoints', [])
            
            if endpoints:
                logger.info("Active endpoints:")
                for endpoint in endpoints:
                    logger.info(f"  - {endpoint['EndpointName']}: {endpoint['EndpointStatus']}")
            else:
                logger.info("No active endpoints found")
                
            return endpoints
            
        except Exception as e:
            logger.error(f"Failed to list endpoints: {e}")
            return []
    
    def full_deployment_pipeline(self, 
                                instance_type='ml.m5.large',
                                wait_for_training=True,
                                test_endpoint=True):
        """Execute complete deployment pipeline."""
        
        logger.info("Starting full deployment pipeline for Ghana fraud detection...")
        
        try:
            # Step 1: Upload sample data
            data_location = self.upload_sample_data()
            
            # Step 2: Create and start training job
            estimator, job_name = self.create_training_job(
                data_location=data_location,
                instance_type=instance_type
            )
            
            # Step 3: Wait for training completion (optional)
            if wait_for_training:
                if not self.wait_for_training(estimator):
                    raise Exception("Training job failed")
            
            # Step 4: Create model
            model, model_name = self.create_model(estimator)
            
            # Step 5: Deploy endpoint
            predictor, endpoint_name = self.deploy_endpoint(
                model, 
                instance_type=instance_type
            )
            
            # Step 6: Test endpoint (optional)
            if test_endpoint:
                self.test_endpoint(predictor)
            
            # Deployment summary
            deployment_info = {
                'model_name': model_name,
                'endpoint_name': endpoint_name,
                'training_job': job_name,
                'deployment_time': datetime.now().isoformat(),
                'instance_type': instance_type,
                'status': 'deployed'
            }
            
            logger.info("=" * 60)
            logger.info("DEPLOYMENT COMPLETE")
            logger.info("=" * 60)
            logger.info(f"Model: {model_name}")
            logger.info(f"Endpoint: {endpoint_name}")
            logger.info(f"Training job: {job_name}")
            logger.info("=" * 60)
            
            return deployment_info
            
        except Exception as e:
            logger.error(f"Deployment pipeline failed: {e}")
            raise

def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description='Ghana Fraud Detection SageMaker Deployment')
    
    parser.add_argument('--action', choices=['train', 'deploy', 'test', 'delete', 'list', 'full'],
                      default='full', help='Deployment action to perform')
    parser.add_argument('--instance-type', default='ml.m5.large',
                      help='SageMaker instance type')
    parser.add_argument('--endpoint-name', help='Endpoint name for operations')
    parser.add_argument('--wait', action='store_true', default=True,
                      help='Wait for training completion')
    parser.add_argument('--test', action='store_true', default=True,
                      help='Test endpoint after deployment')
    parser.add_argument('--region', default='us-east-1',
                      help='AWS region')
    
    return parser.parse_args()

def main():
    """Main deployment function."""
    args = parse_arguments()
    
    try:
        # Initialize deployer
        deployer = GhanaSageMakerDeployer(region=args.region)
        
        if args.action == 'full':
            # Full deployment pipeline
            deployment_info = deployer.full_deployment_pipeline(
                instance_type=args.instance_type,
                wait_for_training=args.wait,
                test_endpoint=args.test
            )
            
            # Save deployment info
            with open('deployment_info.json', 'w') as f:
                json.dump(deployment_info, f, indent=2)
            
        elif args.action == 'train':
            # Training only
            data_location = deployer.upload_sample_data()
            estimator, job_name = deployer.create_training_job(
                data_location=data_location,
                instance_type=args.instance_type
            )
            
            if args.wait:
                deployer.wait_for_training(estimator)
                
        elif args.action == 'list':
            # List endpoints
            deployer.list_endpoints()
            
        elif args.action == 'delete':
            # Delete endpoint
            if args.endpoint_name:
                deployer.delete_endpoint(args.endpoint_name)
            else:
                logger.error("--endpoint-name required for delete action")
                
        else:
            logger.error(f"Action '{args.action}' not fully implemented yet")
        
        logger.info("Deployment script completed successfully!")
        return 0
        
    except Exception as e:
        logger.error(f"Deployment failed: {e}")
        return 1

if __name__ == "__main__":
    import sys
    sys.exit(main())
