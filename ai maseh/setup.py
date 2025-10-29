"""
Setup Script and Architecture Documentation
"""

# =============================================================================
# File: setup.py
# =============================================================================

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_file = Path(__file__).parent / "README.md"
long_description = readme_file.read_text(encoding='utf-8') if readme_file.exists() else ""

setup(
    name="data-cleaning-pro",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Professional data cleaning and preprocessing tool for ML/AI developers",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/data-cleaning-pro",
    packages=find_packages(where='src'),
    package_dir={'': 'src'},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Information Analysis",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Programming Language :: Python :: 3.12",
        "Operating System :: OS Independent",
    ],
    python_requires='>=3.10',
    install_requires=[
        'pandas>=2.0.0',
        'numpy>=1.24.0',
        'scikit-learn>=1.3.0',
        'scipy>=1.11.0',
        'pyarrow>=12.0.0',
        'openpyxl>=3.1.0',
        'chardet>=5.0.0',
        'joblib>=1.3.0',
        'pyyaml>=6.0.0',
        'PyQt6>=6.5.0',
        'streamlit>=1.28.0',
    ],
    extras_require={
        'dev': [
            'pytest>=7.4.0',
            'pytest-cov>=4.1.0',
            'black>=23.0.0',
            'flake8>=6.0.0',
            'mypy>=1.5.0',
        ],
        'ml': [
            'xgboost>=2.0.0',
            'lightgbm>=4.0.0',
            'tensorflow>=2.13.0',
        ],
    },
    entry_points={
        'console_scripts': [
            'data-cleaning-pro=run_app:main',
        ],
    },
    include_package_data=True,
    zip_safe=False,
)


# =============================================================================
# File: docs/ARCHITECTURE.md
# =============================================================================

ARCHITECTURE_MD = """
# Architecture Documentation

## System Overview

Data Cleaning Pro is a modular, production-grade data preprocessing application designed for ML/AI workflows. The architecture follows clean code principles with clear separation of concerns.

## Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    User Interface Layer                      │
├─────────────────────┬───────────────────────────────────────┤
│   PyQt6 Desktop     │      Streamlit Web App                 │
│   (main_window.py)  │      (streamlit_app.py)                │
└─────────────────────┴───────────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Core Business Logic                        │
├──────────────┬──────────────┬──────────────┬────────────────┤
│ DataLoader   │ DataProfiler │ DataCleaner  │ FeatureEngineer│
│              │              │              │                │
│ • Multi-fmt  │ • Stats      │ • Missing    │ • Interactions │
│ • Auto-detect│ • Correlations│• Encoding   │ • Polynomial   │
│ • Chunking   │ • Recommend. │ • Scaling    │ • DateTime     │
│              │              │ • Outliers   │ • Text         │
└──────────────┴──────────────┴──────────────┴────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                  Pipeline & Model Layer                       │
├──────────────────────────┬──────────────────────────────────┤
│   PipelineManager        │      ModelEvaluator              │
│                          │                                  │
│   • Save/Load            │   • Quick Training               │
│   • Reproducibility      │   • Cross-validation             │
│   • Export (pkl/yaml)    │   • Metrics                      │
└──────────────────────────┴──────────────────────────────────┘
                            ▼
┌─────────────────────────────────────────────────────────────┐
│                    Utility Layer                              │
├──────────────────────────┬──────────────────────────────────┤
│   Logger                 │      ReportGenerator             │
│                          │                                  │
│   • Audit trail          │   • HTML Reports                 │
│   • Error tracking       │   • Markdown Export              │
└──────────────────────────┴──────────────────────────────────┘
```

## Component Descriptions

### 1. User Interface Layer

#### PyQt6 Desktop Application
- **File**: `src/gui/main_window.py`
- **Purpose**: Rich desktop GUI with advanced features
- **Features**:
  - Multi-tab interface for different views
  - Real-time data preview (1000 rows max for performance)
  - Drag-and-drop file loading
  - Progress bars for long operations
  - Undo/redo with state management
  - Non-blocking UI using QThread for heavy operations
- **Design Pattern**: MVC (Model-View-Controller)

#### Streamlit Web Application
- **File**: `src/gui/streamlit_app.py`
- **Purpose**: Lightweight web-based alternative
- **Features**:
  - Session state management
  - Reactive UI updates
  - Download buttons for exports
  - Expandable sections for operations
- **Advantage**: No installation needed, browser-based

### 2. Core Business Logic

#### DataLoader (`src/core/data_loader.py`)
- **Responsibilities**:
  - Load multiple file formats (CSV, XLSX, JSON, Parquet)
  - Auto-detect encoding (chardet library)
  - Auto-detect CSV delimiter (csv.Sniffer)
  - Chunked reading for large files (>1GB)
  - Save to various formats
- **Key Methods**:
  - `load_file()`: Main loading method with auto-detection
  - `save_file()`: Export cleaned data
  - `detect_encoding()`, `detect_delimiter()`: Auto-detection utilities
- **Performance**: Uses pyarrow for fast Parquet I/O

#### DataProfiler (`src/core/profiler.py`)
- **Responsibilities**:
  - Generate comprehensive statistics
  - Identify data quality issues
  - Recommend cleaning operations
  - Calculate correlations
- **Output**:
  - Column-level statistics (mean, median, std, skewness, kurtosis)
  - Missing data patterns
  - Outlier counts (IQR and z-score methods)
  - Cardinality analysis
  - Top values for categoricals
- **Algorithm**: Smart recommendations based on thresholds
  - High missing (>50%): Suggest drop or impute
  - Low cardinality numeric (<10): Suggest convert to categorical
  - High cardinality categorical (>50): Suggest target encoding
  - High skewness (|skew| > 2): Suggest log transform

#### DataCleaner (`src/core/cleaner.py`)
- **Responsibilities**:
  - Handle missing values (8 methods)
  - Encode categorical variables (5 methods)
  - Scale numeric features (3 methods)
  - Detect and handle outliers (3 methods)
  - Track operations for undo/redo
  - Maintain audit trail
- **Design Pattern**: Command pattern for undo/redo
- **State Management**:
  - `history[]`: Stack of previous states (max 10)
  - `transform_log[]`: Audit trail with timestamps
  - `original_df`: Immutable original data

**Missing Value Strategies**:
1. **Statistical**: mean, median, mode
2. **Propagation**: forward_fill, backward_fill
3. **ML-based**: KNN imputation (k=5)
4. **Removal**: drop_rows, drop_cols (threshold-based)

**Encoding Strategies**:
1. **One-hot**: Binary columns for each category (threshold: <10 unique)
2. **Label**: Integer encoding (0, 1, 2, ...)
3. **Frequency**: Replace with category frequency
4. **Target**: Replace with mean of target variable (supervised)

**Scaling Methods**:
1. **Standard**: (x - μ) / σ (z-score normalization)
2. **MinMax**: (x - min) / (max - min) → [0, 1]
3. **Robust**: Uses IQR, resistant to outliers

**Outlier Detection**:
1. **IQR**: Q1 - 1.5*IQR and Q3 + 1.5*IQR
2. **Z-score**: |z| > 3 (configurable)
3. **Isolation Forest**: Unsupervised ML algorithm

#### FeatureEngineer (`src/core/feature_engineer.py`)
- **Responsibilities**:
  - Create new features from existing ones
  - Auto-generate useful features
  - Domain-specific transformations
- **Feature Types**:
  - **Interactions**: Multiplicative (X1 * X2)
  - **Polynomial**: X², X³, X1*X2, X1², etc.
  - **DateTime**: year, month, day, hour, weekday, is_weekend, quarter, cyclical (sin/cos)
  - **Text**: length, word_count, avg_word_length, uppercase_ratio, digit_count
  - **Aggregations**: Group-based statistics (mean, std, min, max by group)
  - **Binning**: Quantile or uniform binning
  - **Ratios**: X1 / X2 for numeric pairs

### 3. Pipeline & Model Layer

#### PipelineManager (`src/core/pipeline_manager.py`)
- **Responsibilities**:
  - Save preprocessing pipelines
  - Load and apply pipelines to new data
  - Export to multiple formats
  - Ensure reproducibility
- **Pipeline Format**:
  ```python
  {
    'steps': [
      {'operation': 'handle_missing', 'params': {...}},
      {'operation': 'encode', 'params': {...}},
      ...
    ],
    'metadata': {'created_at': '...', 'version': '1.0'}
  }
  ```
- **Storage Formats**:
  - **Joblib (.pkl)**: Fast, binary, Python-specific
  - **JSON**: Human-readable, portable
  - **YAML**: Most readable, good for config management
- **Design**: sklearn-compatible (BaseEstimator, TransformerMixin)

#### ModelEvaluator (`src/core/model_evaluator.py`)
- **Purpose**: Quick sanity check, not production training
- **Models**:
  - RandomForest (100 trees, n_jobs=-1)
  - GradientBoosting (100 estimators)
  - Linear Regression / Logistic Regression
  - MLP Neural Network (100, 50 hidden units)
- **Metrics**:
  - **Regression**: RMSE, MAE, R²
  - **Classification**: Accuracy, F1 (weighted), AUC (binary)
- **Cross-validation**: k-fold (default k=5, configurable)
- **Output**: Summary report + individual model metrics

### 4. Utility Layer

#### Logger (`src/utils/logger.py`)
- **Features**:
  - File and console logging
  - Timestamped entries
  - Operation tracking
  - Error tracking
- **Storage**: `logs/cleaning_YYYYMMDD_HHMMSS.log`

#### ReportGenerator (`src/utils/report_generator.py`)
- **Formats**:
  - HTML: Styled, interactive reports
  - Markdown: Plain text, easy to version control
- **Content**:
  - Dataset overview
  - Column statistics
  - Recommendations
  - Transformation log
  - Model evaluation results (if available)
- **Use Case**: Documentation, stakeholder communication

## Data Flow

### Typical Workflow

```
1. Load Data
   ├─> DataLoader.load_file()
   ├─> Auto-detect encoding/delimiter
   └─> Return pandas DataFrame

2. Profile Data
   ├─> DataProfiler.generate_full_profile()
   ├─> Calculate statistics
   ├─> Generate recommendations
   └─> Return profile dict

3. Clean Data
   ├─> DataCleaner(df)
   ├─> Apply operations:
   │   ├─> handle_missing()
   │   ├─> encode_categorical()
   │   ├─> scale_features()
   │   └─> handle_outliers()
   └─> Return cleaned DataFrame

4. Engineer Features (Optional)
   ├─> FeatureEngineer(df)
   ├─> auto_engineer() or manual methods
   └─> Return enhanced DataFrame

5. Evaluate (Optional)
   ├─> ModelEvaluator(df, target, task)
   ├─> evaluate_all_models()
   └─> Return metrics dict

6. Save Results
   ├─> DataLoader.save_file() - cleaned data
   ├─> PipelineManager.save_pipeline() - reproducibility
   └─> ReportGenerator.generate_html_report() - documentation
```

## Design Patterns Used

1. **Factory Pattern**: DataLoader creates different loaders based on file extension
2. **Command Pattern**: DataCleaner operations for undo/redo
3. **Strategy Pattern**: Multiple algorithms for encoding, scaling, imputation
4. **Observer Pattern**: GUI updates on data changes
5. **Singleton**: Logger instance
6. **Builder Pattern**: ReportGenerator builds complex reports step-by-step

## Performance Considerations

### Memory Management
- **Chunked Reading**: For files >1GB, process in chunks
- **Sampling**: Load first N rows for quick exploration
- **Copy-on-write**: Avoid unnecessary DataFrame copies
- **Dtype optimization**: Use category dtype for low-cardinality strings

### Computation Optimization
- **Parallel Processing**: 
  - RandomForest uses `n_jobs=-1`
  - KNN imputation can use parallel backend
- **Vectorization**: Use pandas/numpy vectorized operations
- **Lazy Evaluation**: Streamlit caches expensive operations

### UI Responsiveness
- **Threading (PyQt6)**: QThread for long operations
- **Progress Bars**: User feedback during processing
- **Partial Rendering**: Show first 1000 rows in table
- **Caching (Streamlit)**: `@st.cache_data` for expensive computations

## Extensibility

### Adding New File Formats
1. Add format to `DataLoader.SUPPORTED_FORMATS`
2. Implement `_load_<format>()` method
3. Update save methods

### Adding New Cleaning Methods
1. Add method to `DataCleaner` class
2. Update `apply_transform()` logic
3. Add to GUI dropdown/options

### Adding New Models
1. Add model to `ModelEvaluator._get_regressor/classifier()`
2. Update model selection list
3. Configure hyperparameters

### Custom Transformers
```python
from sklearn.base import BaseEstimator, TransformerMixin

class CustomTransformer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        # Your logic here
        return X

# Add to DataCleaner or FeatureEngineer
```

## Testing Strategy

### Unit Tests
- **Coverage Target**: >80%
- **Key Areas**:
  - Data loading (all formats)
  - Each cleaning operation
  - Pipeline save/load
  - Feature engineering
- **Framework**: pytest

### Integration Tests
- End-to-end workflows
- GUI interaction (PyQt6)
- Pipeline reproducibility

### Performance Tests
- Large file handling (>1GB)
- Many columns (>1000)
- Memory profiling

## Deployment

### Local Deployment
```bash
python run_app.py              # Desktop
python run_app.py --web        # Web
```

### Production Considerations
1. **Docker**: Containerize for consistent environment
2. **Database**: Replace CSV with database for large-scale
3. **API**: Wrap core logic in FastAPI/Flask
4. **Cloud**: Deploy Streamlit to Streamlit Cloud/Heroku
5. **Monitoring**: Add logging to cloud service (Datadog, CloudWatch)

## Future Enhancements

### Planned Features
- [ ] Dask integration for big data (>10GB)
- [ ] AutoML integration (auto hyperparameter tuning)
- [ ] Time series specific preprocessing
- [ ] NLP preprocessing (tokenization, embeddings)
- [ ] Computer vision preprocessing (image augmentation)
- [ ] Cloud storage support (S3, GCS, Azure)
- [ ] Real-time collaboration
- [ ] Version control for datasets (DVC integration)
- [ ] A/B testing framework
- [ ] Advanced visualization (plotly, bokeh)

### Technical Debt
- Refactor large classes (>500 lines)
- Add type hints throughout
- Improve error messages
- Add progress callbacks for all long operations
- Optimize DataFrame copies

## Security Considerations

- **File Upload**: Validate file size and type
- **Code Injection**: Sanitize user inputs
- **Data Privacy**: Add option to anonymize PII
- **Pipeline Execution**: Sandbox untrusted pipelines

## License

MIT License - See LICENSE file for details

## Contributors

See CONTRIBUTORS.md for full list.

---

Last Updated: 2024-01-01
Version: 1.0.0
"""

# Save ARCHITECTURE.md
if __name__ == '__main__':
    from pathlib import Path
    docs_dir = Path('docs')
    docs_dir.mkdir(exist_ok=True)
    
    arch_file = docs_dir / 'ARCHITECTURE.md'
    arch_file.write_text(ARCHITECTURE_MD)
    
    print("✅ ARCHITECTURE.md created in docs/ directory")