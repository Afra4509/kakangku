"""
Pipeline Manager - Save and load preprocessing pipelines
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Any, Optional
import joblib
import json
import yaml
from pathlib import Path
from datetime import datetime
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin


class DataCleaningPipeline(BaseEstimator, TransformerMixin):
    """Custom sklearn-compatible pipeline for data cleaning"""
    
    def __init__(self, steps: List[Dict[str, Any]]):
        self.steps = steps
        self.metadata = {
            'created_at': datetime.now().isoformat(),
            'n_steps': len(steps),
            'version': '1.0'
        }
    
    def fit(self, X, y=None):
        """Fit the pipeline (learn parameters)"""
        self.fitted_params_ = {}
        return self
    
    def transform(self, X):
        """Apply all transformations"""
        df = X.copy()
        
        for step in self.steps:
            operation = step['operation']
            params = step['params']
            
            try:
                if operation == 'drop_columns':
                    df = df.drop(columns=params.get('columns', []), errors='ignore')
                
                elif operation == 'fillna':
                    for col, value in params.get('fill_values', {}).items():
                        if col in df.columns:
                            df[col].fillna(value, inplace=True)
                
                elif operation == 'scale':
                    from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
                    scaler_type = params.get('scaler', 'standard')
                    columns = params.get('columns', [])
                    
                    if scaler_type == 'standard':
                        scaler = StandardScaler()
                    elif scaler_type == 'minmax':
                        scaler = MinMaxScaler()
                    else:
                        scaler = RobustScaler()
                    
                    df[columns] = scaler.fit_transform(df[columns])
                
                elif operation == 'encode':
                    encoding_map = params.get('encoding_map', {})
                    for col, mapping in encoding_map.items():
                        if col in df.columns:
                            df[col] = df[col].map(mapping)
                
            except Exception as e:
                print(f"Warning: Failed to apply {operation}: {str(e)}")
                continue
        
        return df
    
    def fit_transform(self, X, y=None):
        """Fit and transform"""
        return self.fit(X, y).transform(X)


class PipelineManager:
    """Manage saving/loading of preprocessing pipelines"""
    
    def __init__(self):
        self.pipeline = None
        self.metadata = {}
    
    def create_pipeline_from_log(self, transform_log: List[Dict]) -> DataCleaningPipeline:
        """Create pipeline from transform log"""
        steps = []
        
        for log_entry in transform_log:
            step = {
                'operation': log_entry['operation'],
                'params': log_entry['params'],
                'timestamp': str(log_entry.get('timestamp', ''))
            }
            steps.append(step)
        
        return DataCleaningPipeline(steps)
    
    def save_pipeline(self,
                     pipeline: DataCleaningPipeline,
                     filepath: str,
                     format: str = 'joblib') -> None:
        """
        Save pipeline to file
        
        Args:
            pipeline: Pipeline object
            filepath: Output filepath
            format: 'joblib' or 'json' or 'yaml'
        """
        filepath = Path(filepath)
        
        if format == 'joblib':
            joblib.dump(pipeline, filepath)
        
        elif format == 'json':
            pipeline_dict = {
                'steps': pipeline.steps,
                'metadata': pipeline.metadata
            }
            with open(filepath, 'w') as f:
                json.dump(pipeline_dict, f, indent=2)
        
        elif format == 'yaml':
            pipeline_dict = {
                'steps': pipeline.steps,
                'metadata': pipeline.metadata
            }
            with open(filepath, 'w') as f:
                yaml.dump(pipeline_dict, f, default_flow_style=False)
    
    def load_pipeline(self, filepath: str, format: str = 'joblib') -> DataCleaningPipeline:
        """Load pipeline from file"""
        filepath = Path(filepath)
        
        if format == 'joblib':
            pipeline = joblib.load(filepath)
        
        elif format == 'json':
            with open(filepath, 'r') as f:
                pipeline_dict = json.load(f)
            pipeline = DataCleaningPipeline(pipeline_dict['steps'])
            pipeline.metadata = pipeline_dict.get('metadata', {})
        
        elif format == 'yaml':
            with open(filepath, 'r') as f:
                pipeline_dict = yaml.safe_load(f)
            pipeline = DataCleaningPipeline(pipeline_dict['steps'])
            pipeline.metadata = pipeline_dict.get('metadata', {})
        
        self.pipeline = pipeline
        return pipeline
    
    def export_config(self, transform_log: List[Dict], filepath: str) -> None:
        """Export transform log as readable config"""
        config = {
            'pipeline_version': '1.0',
            'created_at': datetime.now().isoformat(),
            'transforms': []
        }
        
        for i, log_entry in enumerate(transform_log):
            transform = {
                'step': i + 1,
                'operation': log_entry['operation'],
                'parameters': log_entry['params'],
                'timestamp': str(log_entry.get('timestamp', '')),
                'changes': log_entry.get('changes', {})
            }
            config['transforms'].append(transform)
        
        # Save as YAML for readability
        with open(filepath, 'w') as f:
            yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    
    def apply_pipeline(self, df: pd.DataFrame, pipeline: Optional[DataCleaningPipeline] = None) -> pd.DataFrame:
        """Apply saved pipeline to new data"""
        if pipeline is None:
            pipeline = self.pipeline
        
        if pipeline is None:
            raise ValueError("No pipeline loaded")
        
        return pipeline.transform(df)
    
    def get_pipeline_summary(self, pipeline: Optional[DataCleaningPipeline] = None) -> Dict:
        """Get summary of pipeline steps"""
        if pipeline is None:
            pipeline = self.pipeline
        
        if pipeline is None:
            return {'error': 'No pipeline loaded'}
        
        summary = {
            'n_steps': len(pipeline.steps),
            'metadata': pipeline.metadata,
            'steps': []
        }
        
        for i, step in enumerate(pipeline.steps):
            step_info = {
                'step_number': i + 1,
                'operation': step['operation'],
                'parameters': step['params']
            }
            summary['steps'].append(step_info)
        
        return summary