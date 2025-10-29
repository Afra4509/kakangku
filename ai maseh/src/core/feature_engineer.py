"""
Feature Engineer - Create and transform features
"""
import pandas as pd
import numpy as np
from typing import List, Optional, Tuple
from sklearn.preprocessing import PolynomialFeatures
from itertools import combinations
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """Feature engineering operations"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.created_features = []
    
    def create_interactions(self,
                           columns: Optional[List[str]] = None,
                           interaction_only: bool = True,
                           max_combinations: int = 20) -> pd.DataFrame:
        """
        Create interaction features between columns
        
        Args:
            columns: Columns to create interactions (None = all numeric)
            interaction_only: If False, include polynomial features
            max_combinations: Max number of interactions to create
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        # Limit to avoid explosion
        if len(columns) > 10:
            columns = columns[:10]
        
        count = 0
        for col1, col2 in combinations(columns, 2):
            if count >= max_combinations:
                break
            
            # Multiplicative interaction
            new_col = f"{col1}_x_{col2}"
            self.df[new_col] = self.df[col1] * self.df[col2]
            self.created_features.append(new_col)
            count += 1
        
        return self.df
    
    def create_polynomial(self,
                         columns: List[str],
                         degree: int = 2,
                         include_bias: bool = False) -> pd.DataFrame:
        """Create polynomial features"""
        poly = PolynomialFeatures(degree=degree, include_bias=include_bias)
        
        poly_features = poly.fit_transform(self.df[columns])
        feature_names = poly.get_feature_names_out(columns)
        
        # Add new polynomial features (exclude original columns)
        for i, name in enumerate(feature_names):
            if name not in columns:
                self.df[name] = poly_features[:, i]
                self.created_features.append(name)
        
        return self.df
    
    def create_datetime_features(self, columns: List[str]) -> pd.DataFrame:
        """Extract features from datetime columns"""
        for col in columns:
            if col not in self.df.columns:
                continue
            
            # Try to convert to datetime
            try:
                dt_col = pd.to_datetime(self.df[col], errors='coerce')
            except:
                continue
            
            # Extract components
            self.df[f"{col}_year"] = dt_col.dt.year
            self.df[f"{col}_month"] = dt_col.dt.month
            self.df[f"{col}_day"] = dt_col.dt.day
            self.df[f"{col}_dayofweek"] = dt_col.dt.dayofweek
            self.df[f"{col}_hour"] = dt_col.dt.hour
            self.df[f"{col}_is_weekend"] = dt_col.dt.dayofweek.isin([5, 6]).astype(int)
            self.df[f"{col}_quarter"] = dt_col.dt.quarter
            
            # Cyclical encoding for periodic features
            self.df[f"{col}_month_sin"] = np.sin(2 * np.pi * dt_col.dt.month / 12)
            self.df[f"{col}_month_cos"] = np.cos(2 * np.pi * dt_col.dt.month / 12)
            
            new_features = [
                f"{col}_year", f"{col}_month", f"{col}_day", f"{col}_dayofweek",
                f"{col}_hour", f"{col}_is_weekend", f"{col}_quarter",
                f"{col}_month_sin", f"{col}_month_cos"
            ]
            self.created_features.extend(new_features)
        
        return self.df
    
    def create_text_features(self, columns: List[str]) -> pd.DataFrame:
        """Create basic text features"""
        for col in columns:
            if col not in self.df.columns:
                continue
            
            text_col = self.df[col].astype(str)
            
            # Basic text statistics
            self.df[f"{col}_length"] = text_col.str.len()
            self.df[f"{col}_word_count"] = text_col.str.split().str.len()
            self.df[f"{col}_unique_words"] = text_col.apply(lambda x: len(set(str(x).split())))
            self.df[f"{col}_avg_word_length"] = text_col.apply(
                lambda x: np.mean([len(w) for w in str(x).split()]) if len(str(x).split()) > 0 else 0
            )
            self.df[f"{col}_uppercase_ratio"] = text_col.apply(
                lambda x: sum(1 for c in str(x) if c.isupper()) / len(str(x)) if len(str(x)) > 0 else 0
            )
            self.df[f"{col}_digit_count"] = text_col.str.count(r'\d')
            self.df[f"{col}_special_char_count"] = text_col.str.count(r'[^a-zA-Z0-9\s]')
            
            new_features = [
                f"{col}_length", f"{col}_word_count", f"{col}_unique_words",
                f"{col}_avg_word_length", f"{col}_uppercase_ratio",
                f"{col}_digit_count", f"{col}_special_char_count"
            ]
            self.created_features.extend(new_features)
        
        return self.df
    
    def create_aggregations(self,
                           group_col: str,
                           agg_cols: List[str],
                           agg_funcs: List[str] = ['mean', 'std', 'min', 'max']) -> pd.DataFrame:
        """Create aggregation features by group"""
        if group_col not in self.df.columns:
            return self.df
        
        for agg_col in agg_cols:
            if agg_col not in self.df.columns:
                continue
            
            for func in agg_funcs:
                new_col = f"{agg_col}_{func}_by_{group_col}"
                agg_values = self.df.groupby(group_col)[agg_col].transform(func)
                self.df[new_col] = agg_values
                self.created_features.append(new_col)
        
        return self.df
    
    def create_binning(self,
                      columns: List[str],
                      n_bins: int = 5,
                      strategy: str = 'quantile') -> pd.DataFrame:
        """Bin numeric features into categories"""
        for col in columns:
            if col not in self.df.columns or not pd.api.types.is_numeric_dtype(self.df[col]):
                continue
            
            new_col = f"{col}_binned"
            
            if strategy == 'quantile':
                self.df[new_col] = pd.qcut(self.df[col], q=n_bins, labels=False, duplicates='drop')
            elif strategy == 'uniform':
                self.df[new_col] = pd.cut(self.df[col], bins=n_bins, labels=False)
            
            self.created_features.append(new_col)
        
        return self.df
    
    def create_ratios(self,
                     numerator_cols: List[str],
                     denominator_cols: List[str]) -> pd.DataFrame:
        """Create ratio features"""
        for num_col in numerator_cols:
            for den_col in denominator_cols:
                if num_col == den_col:
                    continue
                
                if num_col in self.df.columns and den_col in self.df.columns:
                    new_col = f"{num_col}_div_{den_col}"
                    self.df[new_col] = self.df[num_col] / (self.df[den_col] + 1e-10)
                    self.created_features.append(new_col)
        
        return self.df
    
    def auto_engineer(self,
                     target_col: Optional[str] = None,
                     max_features: int = 20) -> pd.DataFrame:
        """
        Automatically create useful features
        
        Args:
            target_col: Target column (to avoid creating features from it)
            max_features: Maximum number of features to create
        """
        # Get numeric columns (excluding target)
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if target_col and target_col in numeric_cols:
            numeric_cols.remove(target_col)
        
        # Limit to top correlated or most variant features
        if len(numeric_cols) > 10:
            # Select based on variance
            variances = self.df[numeric_cols].var()
            numeric_cols = variances.nlargest(10).index.tolist()
        
        # Create interactions for top features
        if len(numeric_cols) >= 2:
            self.create_interactions(numeric_cols[:5], max_combinations=10)
        
        # Check for datetime columns
        for col in self.df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                try:
                    self.create_datetime_features([col])
                except:
                    pass
        
        # Check for text columns
        text_cols = self.df.select_dtypes(include=['object']).columns[:3]  # Limit to 3
        for col in text_cols:
            try:
                # Only if it looks like text (not categorical with few values)
                if self.df[col].nunique() > 50:
                    self.create_text_features([col])
            except:
                pass
        
        # Limit total created features
        if len(self.created_features) > max_features:
            # Keep only the first max_features
            features_to_keep = self.created_features[:max_features]
            features_to_drop = self.created_features[max_features:]
            self.df = self.df.drop(columns=features_to_drop)
            self.created_features = features_to_keep
        
        return self.df
    
    def get_created_features(self) -> List[str]:
        """Return list of created feature names"""
        return self.created_features