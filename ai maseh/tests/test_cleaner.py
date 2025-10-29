# =============================================================================
# File: tests/test_cleaner.py
# =============================================================================

from src.core.cleaner import DataCleaner


class TestDataCleaner:
    """Test DataCleaner functionality"""
    
    @pytest.fixture
    def sample_df(self):
        """Create sample DataFrame"""
        return pd.DataFrame({
            'num1': [1, 2, np.nan, 4, 5, 100],
            'num2': [10, 20, 30, 40, 50, 60],
            'cat1': ['A', 'B', 'A', np.nan, 'C', 'B'],
            'cat2': ['X', 'Y', 'X', 'Y', 'X', 'Y']
        })
    
    @pytest.fixture
    def cleaner(self, sample_df):
        return DataCleaner(sample_df)
    
    def test_handle_missing_mean(self, cleaner):
        """Test mean imputation"""
        cleaner.handle_missing(columns=['num1'], method='mean')
        assert cleaner.df['num1'].isna().sum() == 0
    
    def test_handle_missing_mode(self, cleaner):
        """Test mode imputation"""
        cleaner.handle_missing(columns=['cat1'], method='mode')
        assert cleaner.df['cat1'].isna().sum() == 0
    
    def test_drop_rows(self, cleaner):
        """Test dropping rows with missing"""
        initial_len = len(cleaner.df)
        cleaner.handle_missing(columns=['num1'], method='drop_rows')
        assert len(cleaner.df) < initial_len
    
    def test_encoding_label(self, cleaner):
        """Test label encoding"""
        cleaner.encode_categorical(['cat1', 'cat2'], method='label')
        assert pd.api.types.is_numeric_dtype(cleaner.df['cat1'])
    
    def test_encoding_onehot(self, cleaner):
        """Test one-hot encoding"""
        initial_cols = len(cleaner.df.columns)
        cleaner.encode_categorical(['cat2'], method='onehot')
        assert len(cleaner.df.columns) > initial_cols
    
    def test_scaling_standard(self, cleaner):
        """Test standard scaling"""
        original_mean = cleaner.df['num2'].mean()
        cleaner.scale_features(['num2'], method='standard')
        # After standardization, mean should be ~0
        assert abs(cleaner.df['num2'].mean()) < 0.1
    
    def test_outliers_iqr(self, cleaner):
        """Test IQR outlier handling"""
        cleaner.handle_outliers(columns=['num1'], method='iqr', action='cap')
        # The outlier 100 should be capped
        assert cleaner.df['num1'].max() < 100
    
    def test_undo(self, cleaner):
        """Test undo functionality"""
        original_shape = cleaner.df.shape
        cleaner.handle_missing(method='drop_rows')
        cleaner.undo()
        assert cleaner.df.shape == original_shape
    
    def test_reset(self, cleaner):
        """Test reset functionality"""
        original_df = cleaner.df.copy()
        cleaner.handle_missing(method='drop_rows')
        cleaner.reset()
        pd.testing.assert_frame_equal(cleaner.df, original_df)

