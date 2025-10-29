"""
Data Cleaner - Comprehensive cleaning and preprocessing operations
"""
import pandas as pd
import numpy as np
from typing import List, Optional, Dict, Union, Literal
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.ensemble import IsolationForest
from scipy import stats
import warnings
warnings.filterwarnings('ignore')


class DataCleaner:
    """Comprehensive data cleaning and preprocessing"""
    
    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.original_df = df.copy()
        self.history = []  # For undo/redo
        self.transform_log = []  # Audit trail
        
    def _log_operation(self, operation: str, params: Dict, changes: Dict):
        """Log operation for audit trail"""
        log_entry = {
            'operation': operation,
            'params': params,
            'changes': changes,
            'timestamp': pd.Timestamp.now()
        }
        self.transform_log.append(log_entry)
    
    def _save_state(self):
        """Save current state for undo"""
        self.history.append(self.df.copy())
        if len(self.history) > 10:  # Keep last 10 states
            self.history.pop(0)
    
    def undo(self) -> bool:
        """Undo last operation"""
        if len(self.history) > 0:
            self.df = self.history.pop()
            return True
        return False
    
    def reset(self):
        """Reset to original data"""
        self.df = self.original_df.copy()
        self.history = []
        self.transform_log = []
    
    # ==================== MISSING VALUE HANDLING ====================
    
    def handle_missing(self, 
                      columns: Optional[List[str]] = None,
                      method: Literal['drop_rows', 'drop_cols', 'mean', 'median', 
                                    'mode', 'forward_fill', 'backward_fill', 
                                    'knn', 'constant'] = 'mean',
                      constant_value: Optional[Union[int, float, str]] = None,
                      threshold: float = 0.5,
                      knn_neighbors: int = 5) -> pd.DataFrame:
        """
        Handle missing values with various strategies
        
        Args:
            columns: Columns to process (None = all with missing)
            method: Imputation method
            constant_value: Value for constant imputation
            threshold: For drop_cols, drop if missing > threshold
            knn_neighbors: Number of neighbors for KNN imputation
        """
        self._save_state()
        
        if columns is None:
            columns = self.df.columns[self.df.isna().any()].tolist()
        
        rows_before = len(self.df)
        cols_before = len(self.df.columns)
        
        if method == 'drop_rows':
            self.df = self.df.dropna(subset=columns)
        
        elif method == 'drop_cols':
            cols_to_drop = []
            for col in columns:
                if self.df[col].isna().sum() / len(self.df) > threshold:
                    cols_to_drop.append(col)
            self.df = self.df.drop(columns=cols_to_drop)
        
        elif method in ['mean', 'median', 'mode', 'constant']:
            for col in columns:
                if col not in self.df.columns:
                    continue
                    
                if method == 'mean' and pd.api.types.is_numeric_dtype(self.df[col]):
                    self.df[col].fillna(self.df[col].mean(), inplace=True)
                elif method == 'median' and pd.api.types.is_numeric_dtype(self.df[col]):
                    self.df[col].fillna(self.df[col].median(), inplace=True)
                elif method == 'mode':
                    mode_val = self.df[col].mode()
                    if len(mode_val) > 0:
                        self.df[col].fillna(mode_val[0], inplace=True)
                elif method == 'constant':
                    self.df[col].fillna(constant_value, inplace=True)
        
        elif method == 'forward_fill':
            self.df[columns] = self.df[columns].fillna(method='ffill')
        
        elif method == 'backward_fill':
            self.df[columns] = self.df[columns].fillna(method='bfill')
        
        elif method == 'knn':
            numeric_cols = self.df[columns].select_dtypes(include=[np.number]).columns.tolist()
            if numeric_cols:
                imputer = KNNImputer(n_neighbors=knn_neighbors)
                self.df[numeric_cols] = imputer.fit_transform(self.df[numeric_cols])
        
        changes = {
            'rows_removed': rows_before - len(self.df),
            'cols_removed': cols_before - len(self.df.columns),
            'affected_columns': columns
        }
        
        self._log_operation('handle_missing', {'method': method}, changes)
        return self.df
    
    # ==================== ENCODING ====================
    
    def encode_categorical(self,
                          columns: List[str],
                          method: Literal['onehot', 'label', 'ordinal', 'target', 'frequency'] = 'onehot',
                          target_col: Optional[str] = None,
                          onehot_threshold: int = 10,
                          drop_first: bool = False) -> pd.DataFrame:
        """
        Encode categorical variables
        
        Args:
            columns: Columns to encode
            method: Encoding method
            target_col: Target column for target encoding
            onehot_threshold: Max cardinality for one-hot (use label if exceeded)
            drop_first: Drop first category in one-hot
        """
        self._save_state()
        
        for col in columns:
            if col not in self.df.columns:
                continue
            
            if method == 'onehot':
                n_unique = self.df[col].nunique()
                if n_unique <= onehot_threshold:
                    dummies = pd.get_dummies(self.df[col], prefix=col, drop_first=drop_first)
                    self.df = pd.concat([self.df, dummies], axis=1)
                    self.df = self.df.drop(columns=[col])
                else:
                    # Fallback to label encoding for high cardinality
                    le = LabelEncoder()
                    self.df[col] = le.fit_transform(self.df[col].astype(str))
            
            elif method == 'label':
                le = LabelEncoder()
                self.df[col] = le.fit_transform(self.df[col].astype(str))
            
            elif method == 'frequency':
                freq_map = self.df[col].value_counts(normalize=True).to_dict()
                self.df[col] = self.df[col].map(freq_map)
            
            elif method == 'target' and target_col:
                if target_col in self.df.columns:
                    target_mean = self.df.groupby(col)[target_col].mean()
                    self.df[col] = self.df[col].map(target_mean)
        
        self._log_operation('encode_categorical', {'method': method, 'columns': columns}, {})
        return self.df
    
    # ==================== SCALING ====================
    
    def scale_features(self,
                      columns: Optional[List[str]] = None,
                      method: Literal['standard', 'minmax', 'robust'] = 'standard') -> pd.DataFrame:
        """Scale numeric features"""
        self._save_state()
        
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        columns = [c for c in columns if c in self.df.columns]
        
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'minmax':
            scaler = MinMaxScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        
        self.df[columns] = scaler.fit_transform(self.df[columns])
        
        self._log_operation('scale_features', {'method': method, 'columns': columns}, {})
        return self.df
    
    # ==================== OUTLIER HANDLING ====================
    
    def handle_outliers(self,
                       columns: Optional[List[str]] = None,
                       method: Literal['iqr', 'zscore', 'isolation_forest'] = 'iqr',
                       action: Literal['remove', 'cap', 'replace_median'] = 'cap',
                       threshold: float = 1.5) -> pd.DataFrame:
        """
        Detect and handle outliers
        
        Args:
            columns: Columns to check (None = all numeric)
            method: Detection method
            action: How to handle outliers
            threshold: IQR multiplier or z-score threshold
        """
        self._save_state()
        
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        outliers_mask = pd.Series(False, index=self.df.index)
        
        for col in columns:
            if col not in self.df.columns:
                continue
            
            col_data = self.df[col]
            
            if method == 'iqr':
                q1 = col_data.quantile(0.25)
                q3 = col_data.quantile(0.75)
                iqr = q3 - q1
                lower = q1 - threshold * iqr
                upper = q3 + threshold * iqr
                mask = (col_data < lower) | (col_data > upper)
            
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(col_data.dropna()))
                mask = pd.Series(False, index=self.df.index)
                mask.loc[col_data.notna()] = z_scores > threshold
            
            elif method == 'isolation_forest':
                iso_forest = IsolationForest(contamination=0.1, random_state=42)
                predictions = iso_forest.fit_predict(col_data.values.reshape(-1, 1))
                mask = predictions == -1
            
            # Handle outliers
            if action == 'remove':
                outliers_mask |= mask
            elif action == 'cap':
                if method == 'iqr':
                    self.df.loc[mask, col] = self.df.loc[mask, col].clip(lower, upper)
            elif action == 'replace_median':
                median_val = col_data.median()
                self.df.loc[mask, col] = median_val
        
        if action == 'remove':
            rows_before = len(self.df)
            self.df = self.df[~outliers_mask]
            rows_removed = rows_before - len(self.df)
        else:
            rows_removed = 0
        
        self._log_operation('handle_outliers', 
                          {'method': method, 'action': action}, 
                          {'rows_removed': rows_removed})
        return self.df
    
    # ==================== FEATURE TRANSFORMS ====================
    
    def apply_transform(self,
                       columns: List[str],
                       transform: Literal['log', 'sqrt', 'square', 'reciprocal', 
                                         'boxcox', 'yeo_johnson'] = 'log') -> pd.DataFrame:
        """Apply mathematical transformations"""
        self._save_state()
        
        for col in columns:
            if col not in self.df.columns or not pd.api.types.is_numeric_dtype(self.df[col]):
                continue
            
            if transform == 'log':
                # Shift to positive if needed
                min_val = self.df[col].min()
                if min_val <= 0:
                    self.df[col] = np.log1p(self.df[col] - min_val + 1)
                else:
                    self.df[col] = np.log(self.df[col])
            
            elif transform == 'sqrt':
                min_val = self.df[col].min()
                if min_val < 0:
                    self.df[col] = np.sqrt(self.df[col] - min_val)
                else:
                    self.df[col] = np.sqrt(self.df[col])
            
            elif transform == 'square':
                self.df[col] = self.df[col] ** 2
            
            elif transform == 'reciprocal':
                self.df[col] = 1 / (self.df[col] + 1e-10)
            
            elif transform == 'boxcox':
                from scipy.stats import boxcox
                self.df[col], _ = boxcox(self.df[col] + 1 - self.df[col].min())
            
            elif transform == 'yeo_johnson':
                from sklearn.preprocessing import PowerTransformer
                pt = PowerTransformer(method='yeo-johnson')
                self.df[col] = pt.fit_transform(self.df[col].values.reshape(-1, 1)).ravel()
        
        self._log_operation('apply_transform', {'transform': transform, 'columns': columns}, {})
        return self.df
    
    # ==================== ONE-CLICK CLEAN ====================
    
    def auto_clean(self, target_col: Optional[str] = None, aggressive: bool = False) -> Dict:
        """
        Apply recommended cleaning pipeline
        
        Args:
            target_col: Target column for supervised cleaning
            aggressive: If True, apply more aggressive cleaning
        
        Returns:
            Dict with summary of changes
        """
        summary = {'operations': []}
        
        # 1. Drop columns with >80% missing (70% if aggressive)
        threshold = 0.7 if aggressive else 0.8
        missing_pct = self.df.isna().sum() / len(self.df)
        cols_to_drop = missing_pct[missing_pct > threshold].index.tolist()
        if cols_to_drop:
            self.df = self.df.drop(columns=cols_to_drop)
            summary['operations'].append(f"Dropped {len(cols_to_drop)} columns with >{threshold*100}% missing")
        
        # 2. Drop duplicate rows
        n_dupes = self.df.duplicated().sum()
        if n_dupes > 0:
            self.df = self.df.drop_duplicates()
            summary['operations'].append(f"Removed {n_dupes} duplicate rows")
        
        # 3. Impute remaining missing values
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns
        if numeric_cols.any():
            self.handle_missing(columns=numeric_cols.tolist(), method='median')
            summary['operations'].append(f"Imputed missing values in {len(numeric_cols)} numeric columns")
        
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        if categorical_cols.any():
            self.handle_missing(columns=categorical_cols.tolist(), method='mode')
            summary['operations'].append(f"Imputed missing values in {len(categorical_cols)} categorical columns")
        
        # 4. Handle outliers (if aggressive)
        if aggressive and len(numeric_cols) > 0:
            self.handle_outliers(columns=numeric_cols.tolist(), method='iqr', action='cap')
            summary['operations'].append("Capped outliers in numeric columns")
        
        # 5. Encode high-cardinality categoricals
        for col in categorical_cols:
            if self.df[col].nunique() > 50:
                self.encode_categorical([col], method='frequency')
                summary['operations'].append(f"Frequency-encoded high-cardinality column: {col}")
        
        summary['final_shape'] = self.df.shape
        return summary