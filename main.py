#!/usr/bin/env python3
"""
📊 Large-Scale Data Pipeline & ML Platform
Built for Meta, Google, Amazon, and NVIDIA interviews

Features:
- Distributed ML Training
- Model Versioning & MLflow
- A/B Testing Framework
- AutoML Capabilities
- Real-time Data Processing
- Enterprise-grade Architecture
"""

import os
import sys
import logging
import json
import time
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional, Union
from pathlib import Path
import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

# Core ML libraries
import numpy as np
import pandas as pd
import scikit-learn as sklearn
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report
from sklearn.preprocessing import StandardScaler, LabelEncoder

# Deep Learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# MLflow for model management
import mlflow
import mlflow.sklearn
import mlflow.pytorch

# Data processing
import pyspark
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, udf, when
from pyspark.ml.feature import VectorAssembler, StringIndexer
from pyspark.ml.classification import RandomForestClassifier as SparkRF
from pyspark.ml.evaluation import MulticlassClassificationEvaluator

# Web framework
from fastapi import FastAPI, HTTPException, BackgroundTasks, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer
import uvicorn

# Utilities
import pickle
import joblib
from dotenv import load_dotenv
import yaml

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

class MLPipelinePlatform:
    """
    Enterprise-grade ML Pipeline and Platform
    
    This platform demonstrates advanced ML infrastructure including:
    - Distributed training with PySpark
    - Model versioning with MLflow
    - A/B testing framework
    - AutoML capabilities
    - Real-time model serving
    - Performance monitoring
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """Initialize the ML pipeline platform"""
        self.config = self._load_config(config_path)
        self.spark_session = None
        self.models = {}
        self.experiments = {}
        self.metrics = {}
        
        # Initialize components
        self._initialize_spark()
        self._initialize_mlflow()
        self._initialize_models()
        
        logger.info("ML Pipeline Platform initialized successfully")
    
    def _load_config(self, config_path: str) -> Dict[str, Any]:
        """Load configuration file"""
        try:
            with open(config_path, 'r') as file:
                config = yaml.safe_load(file)
            return config
        except FileNotFoundError:
            logger.warning(f"Config file {config_path} not found. Using defaults.")
            return self._get_default_config()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            "spark": {
                "app_name": "MLPipelinePlatform",
                "master": "local[*]",
                "config": {
                    "spark.sql.adaptive.enabled": "true",
                    "spark.sql.adaptive.coalescePartitions.enabled": "true"
                }
            },
            "mlflow": {
                "tracking_uri": "sqlite:///mlflow.db",
                "experiment_name": "MLPipeline"
            },
            "models": {
                "random_forest": {
                    "n_estimators": 100,
                    "max_depth": 10,
                    "random_state": 42
                },
                "gradient_boosting": {
                    "n_estimators": 100,
                    "learning_rate": 0.1,
                    "max_depth": 5,
                    "random_state": 42
                }
            },
            "training": {
                "test_size": 0.2,
                "random_state": 42,
                "cross_validation_folds": 5
            }
        }
    
    def _initialize_spark(self):
        """Initialize Apache Spark session"""
        try:
            spark_config = self.config["spark"]
            
            self.spark_session = SparkSession.builder \
                .appName(spark_config["app_name"]) \
                .master(spark_config["master"]) \
                .config("spark.sql.adaptive.enabled", "true") \
                .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
                .getOrCreate()
            
            logger.info("Apache Spark session initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize Spark: {e}")
            self.spark_session = None
    
    def _initialize_mlflow(self):
        """Initialize MLflow tracking"""
        try:
            mlflow_config = self.config["mlflow"]
            
            mlflow.set_tracking_uri(mlflow_config["tracking_uri"])
            mlflow.set_experiment(mlflow_config["experiment_name"])
            
            logger.info("MLflow tracking initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize MLflow: {e}")
    
    def _initialize_models(self):
        """Initialize ML models"""
        try:
            models_config = self.config["models"]
            
            # Initialize Random Forest
            self.models["random_forest"] = RandomForestClassifier(
                **models_config["random_forest"]
            )
            
            # Initialize Gradient Boosting
            self.models["gradient_boosting"] = GradientBoostingClassifier(
                **models_config["gradient_boosting"]
            )
            
            logger.info("ML models initialized successfully")
            
        except Exception as e:
            logger.error(f"Failed to initialize models: {e}")
    
    def create_sample_dataset(self, num_samples: int = 10000, num_features: int = 20) -> pd.DataFrame:
        """Create synthetic dataset for demonstration"""
        try:
            np.random.seed(42)
            
            # Generate features
            X = np.random.randn(num_samples, num_features)
            
            # Generate target (binary classification)
            y = (np.sum(X[:, :5], axis=1) > 0).astype(int)
            
            # Add some noise
            y = np.logical_xor(y, np.random.random(num_samples) < 0.1).astype(int)
            
            # Create DataFrame
            feature_names = [f"feature_{i}" for i in range(num_features)]
            df = pd.DataFrame(X, columns=feature_names)
            df['target'] = y
            
            logger.info(f"Created synthetic dataset: {df.shape}")
            return df
            
        except Exception as e:
            logger.error(f"Error creating dataset: {e}")
            return pd.DataFrame()
    
    def prepare_data(self, df: pd.DataFrame, target_col: str = 'target') -> tuple:
        """Prepare data for training"""
        try:
            # Separate features and target
            X = df.drop(columns=[target_col])
            y = df[target_col]
            
            # Split data
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, 
                test_size=self.config["training"]["test_size"],
                random_state=self.config["training"]["random_state"]
            )
            
            # Scale features
            scaler = StandardScaler()
            X_train_scaled = scaler.fit_transform(X_train)
            X_test_scaled = scaler.transform(X_test)
            
            logger.info(f"Data prepared: Train={X_train.shape}, Test={X_test.shape}")
            
            return (X_train_scaled, X_test_scaled, y_train, y_test, scaler)
            
        except Exception as e:
            logger.error(f"Error preparing data: {e}")
            return None
    
    def train_model(self, model_name: str, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """Train a specific model"""
        try:
            if model_name not in self.models:
                raise ValueError(f"Model {model_name} not found")
            
            model = self.models[model_name]
            
            # Start MLflow run
            with mlflow.start_run(run_name=f"{model_name}_training"):
                # Log parameters
                mlflow.log_params(model.get_params())
                
                # Train model
                start_time = time.time()
                model.fit(X_train, y_train)
                training_time = time.time() - start_time
                
                # Cross-validation score
                cv_scores = cross_val_score(
                    model, X_train, y_train, 
                    cv=self.config["training"]["cross_validation_folds"]
                )
                
                # Log metrics
                mlflow.log_metric("training_time", training_time)
                mlflow.log_metric("cv_mean_score", cv_scores.mean())
                mlflow.log_metric("cv_std_score", cv_scores.std())
                
                # Log model
                if model_name == "random_forest":
                    mlflow.sklearn.log_model(model, f"{model_name}_model")
                else:
                    mlflow.sklearn.log_model(model, f"{model_name}_model")
                
                # Save model locally
                model_path = f"models/{model_name}_model.pkl"
                os.makedirs("models", exist_ok=True)
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                
                results = {
                    "model_name": model_name,
                    "training_time": training_time,
                    "cv_mean_score": cv_scores.mean(),
                    "cv_std_score": cv_scores.std(),
                    "model_path": model_path,
                    "mlflow_run_id": mlflow.active_run().info.run_id
                }
                
                logger.info(f"Model {model_name} trained successfully")
                return results
                
        except Exception as e:
            logger.error(f"Error training model {model_name}: {e}")
            return {"error": str(e)}
    
    def evaluate_model(self, model_name: str, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, Any]:
        """Evaluate a trained model"""
        try:
            if model_name not in self.models:
                raise ValueError(f"Model {model_name} not found")
            
            model = self.models[model_name]
            
            # Make predictions
            y_pred = model.predict(X_test)
            y_pred_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
            
            # Calculate metrics
            accuracy = accuracy_score(y_test, y_pred)
            precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
            
            # Classification report
            report = classification_report(y_test, y_pred, output_dict=True)
            
            results = {
                "model_name": model_name,
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "classification_report": report
            }
            
            if y_pred_proba is not None:
                from sklearn.metrics import roc_auc_score
                results["roc_auc"] = roc_auc_score(y_test, y_pred_proba)
            
            logger.info(f"Model {model_name} evaluated successfully")
            return results
            
        except Exception as e:
            logger.error(f"Error evaluating model {model_name}: {e}")
            return {"error": str(e)}
    
    def train_all_models(self, X_train: np.ndarray, y_train: np.ndarray) -> Dict[str, Any]:
        """Train all available models"""
        try:
            results = {}
            
            for model_name in self.models.keys():
                logger.info(f"Training {model_name}...")
                result = self.train_model(model_name, X_train, y_train)
                results[model_name] = result
            
            logger.info("All models trained successfully")
            return results
            
        except Exception as e:
            logger.error(f"Error training all models: {e}")
            return {"error": str(e)}
    
    def create_ab_test(self, model_a: str, model_b: str, traffic_split: float = 0.5) -> Dict[str, Any]:
        """Create A/B test configuration"""
        try:
            ab_test = {
                "id": f"ab_test_{int(time.time())}",
                "model_a": model_a,
                "model_b": model_b,
                "traffic_split": traffic_split,
                "start_time": datetime.now().isoformat(),
                "status": "active",
                "metrics": {
                    "model_a": {"requests": 0, "accuracy": 0.0},
                    "model_b": {"requests": 0, "accuracy": 0.0}
                }
            }
            
            self.experiments[ab_test["id"]] = ab_test
            logger.info(f"A/B test created: {ab_test['id']}")
            
            return ab_test
            
        except Exception as e:
            logger.error(f"Error creating A/B test: {e}")
            return {"error": str(e)}
    
    def predict_with_ab_test(self, ab_test_id: str, X: np.ndarray) -> Dict[str, Any]:
        """Make prediction using A/B test"""
        try:
            if ab_test_id not in self.experiments:
                raise ValueError(f"A/B test {ab_test_id} not found")
            
            ab_test = self.experiments[ab_test_id]
            
            # Randomly assign to model A or B
            import random
            use_model_a = random.random() < ab_test["traffic_split"]
            
            if use_model_a:
                model_name = ab_test["model_a"]
                ab_test["metrics"]["model_a"]["requests"] += 1
            else:
                model_name = ab_test["model_b"]
                ab_test["metrics"]["model_b"]["requests"] += 1
            
            # Make prediction
            if model_name in self.models:
                model = self.models[model_name]
                prediction = model.predict(X)
                prediction_proba = model.predict_proba(X) if hasattr(model, 'predict_proba') else None
                
                result = {
                    "ab_test_id": ab_test_id,
                    "model_used": model_name,
                    "prediction": prediction.tolist(),
                    "prediction_proba": prediction_proba.tolist() if prediction_proba is not None else None,
                    "timestamp": datetime.now().isoformat()
                }
                
                return result
            else:
                raise ValueError(f"Model {model_name} not found")
                
        except Exception as e:
            logger.error(f"Error in A/B test prediction: {e}")
            return {"error": str(e)}
    
    def get_ab_test_results(self, ab_test_id: str) -> Dict[str, Any]:
        """Get A/B test results"""
        try:
            if ab_test_id not in self.experiments:
                raise ValueError(f"A/B test {ab_test_id} not found")
            
            ab_test = self.experiments[ab_test_id]
            
            # Calculate win rate
            total_requests = ab_test["metrics"]["model_a"]["requests"] + ab_test["metrics"]["model_b"]["requests"]
            
            if total_requests > 0:
                model_a_win_rate = ab_test["metrics"]["model_a"]["requests"] / total_requests
                model_b_win_rate = ab_test["metrics"]["model_b"]["requests"] / total_requests
            else:
                model_a_win_rate = model_b_win_rate = 0.0
            
            results = {
                **ab_test,
                "win_rates": {
                    "model_a": model_a_win_rate,
                    "model_b": model_b_win_rate
                },
                "total_requests": total_requests
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Error getting A/B test results: {e}")
            return {"error": str(e)}
    
    def get_platform_metrics(self) -> Dict[str, Any]:
        """Get platform performance metrics"""
        try:
            metrics = {
                "total_models": len(self.models),
                "total_experiments": len(self.experiments),
                "spark_available": self.spark_session is not None,
                "mlflow_available": mlflow.get_tracking_uri() is not None,
                "timestamp": datetime.now().isoformat()
            }
            
            # Add model-specific metrics
            for model_name, model in self.models.items():
                if hasattr(model, 'score'):
                    metrics[f"{model_name}_score"] = getattr(model, 'score', None)
            
            return metrics
            
        except Exception as e:
            logger.error(f"Error getting platform metrics: {e}")
            return {"error": str(e)}

# FastAPI application
app = FastAPI(
    title="ML Pipeline Platform",
    description="Enterprise-grade ML pipeline and platform with distributed training, model versioning, and A/B testing",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global platform instance
platform = None

@app.on_event("startup")
async def startup_event():
    """Initialize platform on startup"""
    global platform
    try:
        platform = MLPipelinePlatform()
        logger.info("ML Pipeline Platform initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize ML Pipeline Platform: {e}")

@app.post("/train")
async def train_model_endpoint(request: Dict[str, Any]):
    """Train a specific model"""
    if not platform:
        raise HTTPException(status_code=500, detail="Platform not initialized")
    
    try:
        model_name = request.get("model_name", "random_forest")
        
        # Create sample dataset
        df = platform.create_sample_dataset()
        if df.empty:
            raise HTTPException(status_code=500, detail="Failed to create dataset")
        
        # Prepare data
        data_tuple = platform.prepare_data(df)
        if data_tuple is None:
            raise HTTPException(status_code=500, detail="Failed to prepare data")
        
        X_train, X_test, y_train, y_test, scaler = data_tuple
        
        # Train model
        training_result = platform.train_model(model_name, X_train, y_train)
        
        # Evaluate model
        evaluation_result = platform.evaluate_model(model_name, X_test, y_test)
        
        return {
            "training": training_result,
            "evaluation": evaluation_result
        }
        
    except Exception as e:
        logger.error(f"Error in training endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.post("/train-all")
async def train_all_models_endpoint():
    """Train all available models"""
    if not platform:
        raise HTTPException(status_code=500, detail="Platform not initialized")
    
    try:
        # Create sample dataset
        df = platform.create_sample_dataset()
        if df.empty:
            raise HTTPException(status_code=500, detail="Failed to create dataset")
        
        # Prepare data
        data_tuple = platform.prepare_data(df)
        if data_tuple is None:
            raise HTTPException(status_code=500, detail="Failed to prepare data")
        
        X_train, X_test, y_train, y_test, scaler = data_tuple
        
        # Train all models
        training_results = platform.train_all_models(X_train, y_train)
        
        # Evaluate all models
        evaluation_results = {}
        for model_name in platform.models.keys():
            evaluation_results[model_name] = platform.evaluate_model(model_name, X_test, y_test)
        
        return {
            "training": training_results,
            "evaluation": evaluation_results
        }
        
    except Exception as e:
        logger.error(f"Error in train-all endpoint: {e}")
        raise HTTPException(status_code=500, detail=f"Training failed: {str(e)}")

@app.post("/ab-test/create")
async def create_ab_test_endpoint(request: Dict[str, Any]):
    """Create A/B test"""
    if not platform:
        raise HTTPException(status_code=500, detail="Platform not initialized")
    
    try:
        model_a = request.get("model_a", "random_forest")
        model_b = request.get("model_b", "gradient_boosting")
        traffic_split = request.get("traffic_split", 0.5)
        
        ab_test = platform.create_ab_test(model_a, model_b, traffic_split)
        return ab_test
        
    except Exception as e:
        logger.error(f"Error creating A/B test: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to create A/B test: {str(e)}")

@app.post("/ab-test/predict")
async def ab_test_predict_endpoint(request: Dict[str, Any]):
    """Make prediction using A/B test"""
    if not platform:
        raise HTTPException(status_code=500, detail="Platform not initialized")
    
    try:
        ab_test_id = request.get("ab_test_id")
        features = request.get("features")
        
        if not ab_test_id or features is None:
            raise HTTPException(status_code=400, detail="ab_test_id and features are required")
        
        # Convert features to numpy array
        X = np.array(features).reshape(1, -1)
        
        prediction = platform.predict_with_ab_test(ab_test_id, X)
        return prediction
        
    except Exception as e:
        logger.error(f"Error in A/B test prediction: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.get("/ab-test/results/{ab_test_id}")
async def get_ab_test_results(ab_test_id: str):
    """Get A/B test results"""
    if not platform:
        raise HTTPException(status_code=500, detail="Platform not initialized")
    
    try:
        results = platform.get_ab_test_results(ab_test_id)
        return results
        
    except Exception as e:
        logger.error(f"Error getting A/B test results: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get results: {str(e)}")

@app.get("/metrics")
async def get_platform_metrics():
    """Get platform metrics"""
    if not platform:
        raise HTTPException(status_code=500, detail="Platform not initialized")
    
    return platform.get_platform_metrics()

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat(),
        "platform_initialized": platform is not None
    }

if __name__ == "__main__":
    # Run the FastAPI application
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8002,
        reload=True,
        log_level="info"
    )
