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