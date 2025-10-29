"""
Data Profiler - Generate comprehensive data statistics and insights
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class DataProfiler:
    """Generate comprehensive data profiles and statistics"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.profile = {}
        
    def generate_full_profile(self) -> Dict:
        """Generate complete data profile"""
        self.profile = {
            'overview': self._get_overview(),
            'columns': self._get_column_details(),
            'correlations': self._get_correlations(),
            'missing_patterns': self._get_missing_patterns(),
            'recommendations': self._get_recommendations()
        }
        return self.profile
    
    def _get_overview(self) -> Dict:
        """Get dataset overview"""
        return {
            'n_rows': len(self.df),
            'n_columns': len(self.df.columns),
            'memory_usage_mb': self.df.memory_usage(deep=True).sum() / (1024**2),
            'n_duplicates': self.df.duplicated().sum(),
            'duplicate_pct': (self.df.duplicated().sum() / len(self.df) * 100),
            'total_missing': self.df.isna().sum().sum(),
            'missing_pct': (self.df.isna().sum().sum() / (len(self.df) * len(self.df.columns)) * 100)
        }
    
    def _get_column_details(self) -> List[Dict]:
        """Get detailed column statistics"""
        column_stats = []
        
        for col in self.df.columns:
            col_data = self.df[col]
            
            stats_dict = {
                'name': col,
                'dtype': str(col_data.dtype),
                'is_numeric': pd.api.types.is_numeric_dtype(col_data),
                'is_categorical': pd.api.types.is_categorical_dtype(col_data) or pd.api.types.is_object_dtype(col_data),
                'missing_count': col_data.isna().sum(),
                'missing_pct': (col_data.isna().sum() / len(col_data) * 100),
                'n_unique': col_data.nunique(),
                'cardinality': col_data.nunique() / len(col_data) if len(col_data) > 0 else 0,
            }
            
            # Numeric statistics
            if stats_dict['is_numeric']:
                col_clean = col_data.dropna()
                if len(col_clean) > 0:
                    stats_dict.update({
                        'mean': float(col_clean.mean()),
                        'median': float(col_clean.median()),
                        'std': float(col_clean.std()),
                        'min': float(col_clean.min()),
                        'max': float(col_clean.max()),
                        'q25': float(col_clean.quantile(0.25)),
                        'q75': float(col_clean.quantile(0.75)),
                        'skewness': float(col_clean.skew()),
                        'kurtosis': float(col_clean.kurtosis()),
                        'n_zeros': (col_clean == 0).sum(),
                        'n_outliers_iqr': self._count_outliers_iqr(col_clean),
                        'n_outliers_zscore': self._count_outliers_zscore(col_clean)
                    })
            
            # Categorical statistics
            if stats_dict['is_categorical']:
                value_counts = col_data.value_counts()
                stats_dict.update({
                    'top_values': value_counts.head(5).to_dict(),
                    'mode': str(col_data.mode().iloc[0]) if len(col_data.mode()) > 0 else None,
                    'mode_frequency': int(value_counts.iloc[0]) if len(value_counts) > 0 else 0,
                    'mode_pct': (value_counts.iloc[0] / len(col_data) * 100) if len(value_counts) > 0 else 0
                })
            
            column_stats.append(stats_dict)
        
        return column_stats
    
    def _count_outliers_iqr(self, series: pd.Series) -> int:
        """Count outliers using IQR method"""
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        return ((series < lower) | (series > upper)).sum()
    
    def _count_outliers_zscore(self, series: pd.Series, threshold: float = 3) -> int:
        """Count outliers using z-score method"""
        z_scores = np.abs(stats.zscore(series))
        return (z_scores > threshold).sum()
    
    def _get_correlations(self) -> Dict:
        """Calculate correlation matrix for numeric columns"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        
        if len(numeric_cols) < 2:
            return {'available': False}
        
        corr_matrix = self.df[numeric_cols].corr()
        
        # Find high correlations
        high_corr = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                if abs(corr_matrix.iloc[i, j]) > 0.7:
                    high_corr.append({
                        'col1': corr_matrix.columns[i],
                        'col2': corr_matrix.columns[j],
                        'correlation': float(corr_matrix.iloc[i, j])
                    })
        
        return {
            'available': True,
            'matrix': corr_matrix.to_dict(),
            'high_correlations': high_corr
        }
    
    def _get_missing_patterns(self) -> Dict:
        """Analyze missing data patterns"""
        missing_counts = self.df.isna().sum()
        missing_cols = missing_counts[missing_counts > 0].sort_values(ascending=False)
        
        return {
            'columns_with_missing': len(missing_cols),
            'top_missing_columns': missing_cols.head(10).to_dict(),
            'rows_with_missing': self.df.isna().any(axis=1).sum(),
            'rows_all_missing': self.df.isna().all(axis=1).sum()
        }
    
    def _get_recommendations(self) -> List[Dict]:
        """Generate auto recommendations for cleaning"""
        recommendations = []
        
        for col_info in self._get_column_details():
            col = col_info['name']
            
            # High missing rate
            if col_info['missing_pct'] > 50:
                recommendations.append({
                    'column': col,
                    'issue': 'high_missing',
                    'severity': 'high',
                    'message': f"Column has {col_info['missing_pct']:.1f}% missing values",
                    'suggestion': 'Consider dropping column or imputing'
                })
            
            # Low cardinality numeric (possibly should be categorical)
            if col_info['is_numeric'] and col_info['n_unique'] < 10:
                recommendations.append({
                    'column': col,
                    'issue': 'low_cardinality_numeric',
                    'severity': 'medium',
                    'message': f"Numeric column with only {col_info['n_unique']} unique values",
                    'suggestion': 'Consider converting to categorical'
                })
            
            # High cardinality categorical
            if col_info['is_categorical'] and col_info['n_unique'] > 50:
                recommendations.append({
                    'column': col,
                    'issue': 'high_cardinality_categorical',
                    'severity': 'medium',
                    'message': f"Categorical column with {col_info['n_unique']} unique values",
                    'suggestion': 'Consider target encoding or binning'
                })
            
            # High skewness
            if col_info['is_numeric'] and 'skewness' in col_info:
                if abs(col_info['skewness']) > 2:
                    recommendations.append({
                        'column': col,
                        'issue': 'high_skewness',
                        'severity': 'low',
                        'message': f"High skewness: {col_info['skewness']:.2f}",
                        'suggestion': 'Consider log transform or power transform'
                    })
            
            # Outliers
            if col_info['is_numeric'] and 'n_outliers_iqr' in col_info:
                outlier_pct = col_info['n_outliers_iqr'] / len(self.df) * 100
                if outlier_pct > 5:
                    recommendations.append({
                        'column': col,
                        'issue': 'outliers',
                        'severity': 'medium',
                        'message': f"{outlier_pct:.1f}% outliers detected (IQR method)",
                        'suggestion': 'Consider winsorizing or capping'
                    })
        
        return recommendations
    
    def get_target_correlation(self, target_col: str) -> pd.Series:
        """Get correlation of all numeric features with target"""
        if target_col not in self.df.columns:
            raise ValueError(f"Target column '{target_col}' not found")
        
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        correlations = {}
        
        for col in numeric_cols:
            if col != target_col:
                corr = self.df[col].corr(self.df[target_col])
                if not np.isnan(corr):
                    correlations[col] = corr
        
        return pd.Series(correlations).sort_values(ascending=False)
    
    def suggest_top_features(self, target_col: Optional[str] = None, top_k: int = 10) -> List[str]:
        """Suggest top k features for modeling based on various criteria"""
        scores = {}
        
        for col_info in self._get_column_details():
            col = col_info['name']
            if col == target_col:
                continue
            
            score = 0
            
            # Low missing is good
            score += (100 - col_info['missing_pct']) * 0.3
            
            # Numeric is preferred
            if col_info['is_numeric']:
                score += 20
                
                # Low skewness is good
                if 'skewness' in col_info:
                    score += max(0, 10 - abs(col_info['skewness']))
            
            # Moderate cardinality is good
            if 0.01 < col_info['cardinality'] < 0.9:
                score += 15
            
            scores[col] = score
        
        # If target provided, add correlation bonus
        if target_col and target_col in self.df.columns:
            try:
                target_corr = self.get_target_correlation(target_col)
                for col in target_corr.index:
                    if col in scores:
                        scores[col] += abs(target_corr[col]) * 30
            except:
                pass
        
        # Sort and return top k
        sorted_features = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [f[0] for f in sorted_features[:top_k]]