"""
Unit Tests and Main Application Runner
"""

# =============================================================================
# File: tests/test_loader.py
# =============================================================================

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys
sys.path.append(str(Path(__file__).parent.parent))

from src.core.data_loader import DataLoader


class TestDataLoader:
    """Test DataLoader functionality"""
    
    @pytest.fixture
    def loader(self):
        return DataLoader()
    
    @pytest.fixture
    def sample_csv(self, tmp_path):
        """Create sample CSV file"""
        df = pd.DataFrame({
            'A': [1, 2, 3, 4, 5],
            'B': ['a', 'b', 'c', 'd', 'e'],
            'C': [1.1, 2.2, 3.3, 4.4, 5.5]
        })
        file_path = tmp_path / "test.csv"
        df.to_csv(file_path, index=False)
        return str(file_path)
    
    def test_load_csv(self, loader, sample_csv):
        """Test CSV loading"""
        df = loader.load_file(sample_csv)
        assert len(df) == 5
        assert len(df.columns) == 3
        assert list(df.columns) == ['A', 'B', 'C']
    
    def test_load_csv_with_sampling(self, loader, sample_csv):
        """Test CSV loading with sampling"""
        df = loader.load_file(sample_csv, sample_rows=3)
        assert len(df) == 3
    
    def test_save_csv(self, loader, tmp_path):
        """Test CSV saving"""
        df = pd.DataFrame({'A': [1, 2, 3], 'B': [4, 5, 6]})
        output_path = tmp_path / "output.csv"
        loader.save_file(df, str(output_path))
        assert output_path.exists()
        
        # Load and verify
        loaded_df = pd.read_csv(output_path)
        assert len(loaded_df) == 3
    
    def test_get_file_info(self, loader, sample_csv):
        """Test file info retrieval"""
        info = loader.get_file_info(sample_csv)
        assert info['exists'] == True
        assert info['format'] == '.csv'
        assert info['size_mb'] > 0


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


# =============================================================================
# File: tests/test_pipeline.py
# =============================================================================

from src.core.pipeline_manager import PipelineManager, DataCleaningPipeline


class TestPipelineManager:
    """Test PipelineManager functionality"""
    
    @pytest.fixture
    def sample_pipeline(self):
        steps = [
            {
                'operation': 'fillna',
                'params': {'fill_values': {'A': 0, 'B': 'missing'}},
                'timestamp': '2024-01-01'
            },
            {
                'operation': 'scale',
                'params': {'scaler': 'standard', 'columns': ['A']},
                'timestamp': '2024-01-01'
            }
        ]
        return DataCleaningPipeline(steps)
    
    @pytest.fixture
    def manager(self):
        return PipelineManager()
    
    def test_save_load_joblib(self, manager, sample_pipeline, tmp_path):
        """Test saving and loading pipeline (joblib)"""
        filepath = tmp_path / "pipeline.pkl"
        manager.save_pipeline(sample_pipeline, str(filepath), format='joblib')
        
        loaded_pipeline = manager.load_pipeline(str(filepath), format='joblib')
        assert len(loaded_pipeline.steps) == len(sample_pipeline.steps)
    
    def test_save_load_json(self, manager, sample_pipeline, tmp_path):
        """Test saving and loading pipeline (JSON)"""
        filepath = tmp_path / "pipeline.json"
        manager.save_pipeline(sample_pipeline, str(filepath), format='json')
        
        loaded_pipeline = manager.load_pipeline(str(filepath), format='json')
        assert len(loaded_pipeline.steps) == len(sample_pipeline.steps)
    
    def test_pipeline_transform(self, sample_pipeline):
        """Test pipeline transformation"""
        df = pd.DataFrame({
            'A': [1, 2, np.nan, 4],
            'B': ['x', 'y', np.nan, 'z']
        })
        
        transformed_df = sample_pipeline.transform(df)
        assert transformed_df['A'].isna().sum() == 0  # Should be filled
        assert transformed_df['B'].isna().sum() == 0  # Should be filled
    
    def test_pipeline_summary(self, manager, sample_pipeline):
        """Test pipeline summary"""
        summary = manager.get_pipeline_summary(sample_pipeline)
        assert summary['n_steps'] == 2
        assert len(summary['steps']) == 2


# =============================================================================
# File: run_app.py - Main Application Runner
# =============================================================================

"""
Main Application Runner
Launch the Data Cleaning Pro application

Usage:
    python run_app.py              # Launch PyQt6 GUI
    python run_app.py --web        # Launch Streamlit web app
    python run_app.py --demo       # Run demo script
"""

import sys
import argparse
from pathlib import Path


def launch_pyqt6():
    """Launch PyQt6 desktop application"""
    try:
        from PyQt6.QtWidgets import QApplication
        from src.gui.main_window import DataCleaningMainWindow
        
        print("🚀 Launching Data Cleaning Pro (PyQt6)...")
        
        app = QApplication(sys.argv)
        app.setStyle('Fusion')
        
        window = DataCleaningMainWindow()
        window.show()
        
        sys.exit(app.exec())
    
    except ImportError as e:
        print("❌ Error: PyQt6 not installed")
        print("   Install with: pip install PyQt6")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error launching application: {str(e)}")
        sys.exit(1)


def launch_streamlit():
    """Launch Streamlit web application"""
    import subprocess
    
    print("🚀 Launching Data Cleaning Pro (Streamlit)...")
    
    try:
        streamlit_app = Path(__file__).parent / "src" / "gui" / "streamlit_app.py"
        subprocess.run(["streamlit", "run", str(streamlit_app)])
    
    except FileNotFoundError:
        print("❌ Error: Streamlit not installed")
        print("   Install with: pip install streamlit")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error launching Streamlit: {str(e)}")
        sys.exit(1)


def run_demo():
    """Run demo script"""
    print("🎬 Running Demo...")
    
    try:
        # First generate sample data
        print("\n1️⃣  Generating sample data...")
        from examples.generate_sample_data import generate_sample_data
        df = generate_sample_data(1000)
        df.to_csv('examples/sample_data.csv', index=False)
        print("   ✅ Sample data created")
        
        # Run demos
        print("\n2️⃣  Running cleaning demo...")
        from examples.demo_pipeline import (
            demo_basic_cleaning,
            demo_feature_engineering,
            demo_auto_clean
        )
        
        demo_basic_cleaning()
        print("\n" + "="*60 + "\n")
        
        demo_feature_engineering()
        print("\n" + "="*60 + "\n")
        
        demo_auto_clean()
        
        print("\n✅ Demo completed!")
        print("\nℹ️  Check examples/ folder for:")
        print("   • sample_data.csv - Generated dataset")
        print("   • cleaned_data.csv - Cleaned output")
        print("   • sample_pipeline.pkl - Saved pipeline")
    
    except Exception as e:
        print(f"❌ Error running demo: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(
        description="Data Cleaning Pro - ML Preprocessing Tool"
    )
    
    parser.add_argument(
        '--web',
        action='store_true',
        help='Launch Streamlit web interface instead of PyQt6'
    )
    
    parser.add_argument(
        '--demo',
        action='store_true',
        help='Run demo script to see programmatic usage'
    )
    
    parser.add_argument(
        '--test',
        action='store_true',
        help='Run unit tests'
    )
    
    args = parser.parse_args()
    
    # Print banner
    print("=" * 60)
    print("  🧹 Data Cleaning Pro - ML Preprocessing Tool")
    print("=" * 60)
    print()
    
    if args.test:
        # Run tests
        import subprocess
        print("🧪 Running unit tests...")
        subprocess.run(["pytest", "tests/", "-v"])
    
    elif args.demo:
        run_demo()
    
    elif args.web:
        launch_streamlit()
    
    else:
        # Default: Launch PyQt6
        launch_pyqt6()


if __name__ == '__main__':
    main()