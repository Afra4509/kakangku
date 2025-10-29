"""
Generate Sample Dataset and Demo Script
File: examples/generate_sample_data.py
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Set seed for reproducibility
np.random.seed(42)

def generate_sample_data(n_rows=1000):
    """Generate sample dataset for testing"""
    
    # Generate base data
    data = {
        # Numeric features
        'age': np.random.randint(18, 80, n_rows),
        'income': np.random.lognormal(10, 1, n_rows),
        'credit_score': np.random.normal(650, 100, n_rows),
        'loan_amount': np.random.uniform(1000, 50000, n_rows),
        'monthly_payment': np.random.uniform(100, 2000, n_rows),
        
        # Categorical features
        'gender': np.random.choice(['M', 'F', 'Other'], n_rows, p=[0.48, 0.48, 0.04]),
        'education': np.random.choice(['High School', 'Bachelor', 'Master', 'PhD'], n_rows, 
                                     p=[0.3, 0.4, 0.2, 0.1]),
        'employment_type': np.random.choice(['Full-time', 'Part-time', 'Self-employed', 'Unemployed'], 
                                           n_rows, p=[0.6, 0.2, 0.15, 0.05]),
        'city': np.random.choice(['NYC', 'LA', 'Chicago', 'Houston', 'Phoenix', 'Philadelphia', 
                                 'San Antonio', 'San Diego', 'Dallas', 'San Jose'], n_rows),
        
        # High cardinality categorical
        'customer_id': [f'CUST_{i:06d}' for i in range(n_rows)],
        'zip_code': np.random.randint(10000, 99999, n_rows).astype(str),
        
        # DateTime
        'application_date': [datetime(2023, 1, 1) + timedelta(days=int(x)) 
                            for x in np.random.uniform(0, 365, n_rows)],
        
        # Text feature
        'comments': [f"Customer feedback {i}" if np.random.random() > 0.3 else "" 
                    for i in range(n_rows)],
        
        # Target variable (for model evaluation)
        'approved': np.random.choice([0, 1], n_rows, p=[0.4, 0.6])
    }
    
    df = pd.DataFrame(data)
    
    # Add missing values (15%)
    missing_mask = np.random.random(df.shape) < 0.15
    df = df.mask(missing_mask)
    
    # Add outliers to numeric columns
    outlier_indices = np.random.choice(n_rows, size=int(n_rows * 0.05), replace=False)
    df.loc[outlier_indices, 'income'] *= 10
    df.loc[outlier_indices, 'credit_score'] += 300
    
    # Add some duplicates
    duplicate_indices = np.random.choice(n_rows, size=int(n_rows * 0.02), replace=False)
    df = pd.concat([df, df.iloc[duplicate_indices]], ignore_index=True)
    
    return df


# Generate and save
if __name__ == '__main__':
    df = generate_sample_data(1000)
    df.to_csv('examples/sample_data.csv', index=False)
    print(f"✅ Generated sample data: {df.shape}")
    print(f"   Missing values: {df.isna().sum().sum()}")
    print(f"   Duplicates: {df.duplicated().sum()}")


# =============================================================================
# DEMO SCRIPT - Programmatic Usage
# File: examples/demo_pipeline.py
# =============================================================================

"""
Demo: Programmatic usage of Data Cleaning Pro
"""

def demo_basic_cleaning():
    """Basic cleaning pipeline demo"""
    from src.core.data_loader import DataLoader
    from src.core.profiler import DataProfiler
    from src.core.cleaner import DataCleaner
    from src.core.pipeline_manager import PipelineManager
    
    print("🧹 Data Cleaning Pro - Demo")
    print("=" * 60)
    
    # 1. Load data
    print("\n📁 Loading data...")
    loader = DataLoader()
    df = loader.load_file('examples/sample_data.csv')
    print(f"   Loaded: {df.shape}")
    
    # 2. Profile data
    print("\n📊 Profiling data...")
    profiler = DataProfiler(df)
    profile = profiler.generate_full_profile()
    
    print(f"   Rows: {profile['overview']['n_rows']:,}")
    print(f"   Columns: {profile['overview']['n_columns']}")
    print(f"   Missing: {profile['overview']['missing_pct']:.2f}%")
    print(f"   Recommendations: {len(profile['recommendations'])}")
    
    # 3. Clean data
    print("\n🛠️  Cleaning data...")
    cleaner = DataCleaner(df)
    
    # Handle missing values
    cleaner.handle_missing(method='median')
    print("   ✓ Missing values handled")
    
    # Encode categorical
    categorical_cols = ['gender', 'education', 'employment_type']
    cleaner.encode_categorical(categorical_cols, method='onehot')
    print("   ✓ Categorical features encoded")
    
    # Scale numeric features
    cleaner.scale_features(method='standard')
    print("   ✓ Numeric features scaled")
    
    # Handle outliers
    cleaner.handle_outliers(method='iqr', action='cap')
    print("   ✓ Outliers handled")
    
    cleaned_df = cleaner.df
    print(f"\n   Final shape: {cleaned_df.shape}")
    
    # 4. Save pipeline
    print("\n💾 Saving pipeline...")
    pipeline_manager = PipelineManager()
    pipeline = pipeline_manager.create_pipeline_from_log(cleaner.transform_log)
    pipeline_manager.save_pipeline(pipeline, 'examples/sample_pipeline.pkl', format='joblib')
    print("   ✓ Pipeline saved")
    
    # 5. Save cleaned data
    loader.save_file(cleaned_df, 'examples/cleaned_data.csv')
    print("   ✓ Cleaned data saved")
    
    print("\n✅ Demo completed successfully!")


def demo_feature_engineering():
    """Feature engineering demo"""
    from src.core.data_loader import DataLoader
    from src.core.feature_engineer import FeatureEngineer
    
    print("\n⚙️  Feature Engineering Demo")
    print("=" * 60)
    
    loader = DataLoader()
    df = loader.load_file('examples/sample_data.csv')
    
    # Drop rows with missing target
    df = df.dropna(subset=['approved'])
    
    engineer = FeatureEngineer(df)
    
    # Auto engineer
    print("\n   Creating features...")
    engineer.auto_engineer(target_col='approved', max_features=20)
    
    print(f"   Created {len(engineer.created_features)} features")
    print(f"   Feature examples: {engineer.created_features[:5]}")
    
    # Manual features
    engineer.create_interactions(columns=['age', 'income', 'credit_score'])
    print(f"   + Interaction features")
    
    # DateTime features
    engineer.create_datetime_features(['application_date'])
    print(f"   + DateTime features")
    
    print(f"\n   Final dataset: {engineer.df.shape}")


def demo_model_evaluation():
    """Model evaluation demo"""
    from src.core.data_loader import DataLoader
    from src.core.cleaner import DataCleaner
    from src.core.model_evaluator import ModelEvaluator
    
    print("\n🤖 Model Evaluation Demo")
    print("=" * 60)
    
    # Load and clean
    loader = DataLoader()
    df = loader.load_file('examples/sample_data.csv')
    
    # Basic cleaning
    cleaner = DataCleaner(df)
    cleaner.handle_missing(method='median')
    
    # Drop text and datetime for simplicity
    df = cleaner.df.drop(columns=['comments', 'application_date', 'customer_id', 'zip_code'], errors='ignore')
    
    # Encode categorical
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    if 'approved' in categorical_cols:
        categorical_cols.remove('approved')
    
    cleaner.df = df
    cleaner.encode_categorical(categorical_cols, method='label')
    df = cleaner.df
    
    # Remove rows with missing target
    df = df.dropna(subset=['approved'])
    
    print(f"\n   Dataset ready: {df.shape}")
    
    # Evaluate
    evaluator = ModelEvaluator(df, 'approved', 'classification')
    
    print("\n   Training models...")
    results = evaluator.evaluate_all_models(cv_folds=3)
    
    # Print summary
    print("\n" + evaluator.get_summary_report())
    
    best_model, best_metrics = evaluator.get_best_model()
    print(f"\n🏆 Best Model: {best_model.upper()}")


def demo_auto_clean():
    """Auto clean demo"""
    from src.core.data_loader import DataLoader
    from src.core.cleaner import DataCleaner
    
    print("\n✨ Auto Clean Demo")
    print("=" * 60)
    
    loader = DataLoader()
    df = loader.load_file('examples/sample_data.csv')
    
    print(f"\n   Original: {df.shape}")
    print(f"   Missing: {df.isna().sum().sum()}")
    
    cleaner = DataCleaner(df)
    summary = cleaner.auto_clean(aggressive=False)
    
    print("\n   Operations performed:")
    for op in summary['operations']:
        print(f"   • {op}")
    
    print(f"\n   Final: {summary['final_shape']}")


if __name__ == '__main__':
    # Run all demos
    demo_basic_cleaning()
    print("\n" + "=" * 60 + "\n")
    
    demo_feature_engineering()
    print("\n" + "=" * 60 + "\n")
    
    demo_model_evaluation()
    print("\n" + "=" * 60 + "\n")
    
    demo_auto_clean()