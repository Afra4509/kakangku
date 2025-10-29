# 🧹 Data Cleaning Pro - ML Preprocessing Tool

A professional, production-ready GUI application for data cleaning and preprocessing, specifically designed for ML/AI developers. Built with Python, featuring both desktop (PyQt6) and web-based (Streamlit) interfaces.

![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

## ✨ Features

### 📁 **Multi-Format Support**
- Load: CSV, XLSX, JSON, Parquet
- Auto-detect encoding and delimiters
- Chunked reading for large files
- Sampling options for quick exploration

### 🔍 **Comprehensive Data Profiling**
- Column statistics (dtype, missing%, unique values, cardinality)
- Descriptive statistics for numeric features
- Correlation analysis and heatmaps
- Missing data patterns
- **Auto-recommendations** for cleaning operations

### 🛠️ **Advanced Cleaning Tools**

#### Missing Values
- Drop rows/columns by threshold
- Imputation: mean, median, mode, KNN, forward/backward fill
- Group-based imputation

#### Encoding
- One-hot encoding (with cardinality threshold)
- Label encoding
- Frequency encoding
- Target encoding

#### Scaling
- StandardScaler (z-score normalization)
- MinMaxScaler (0-1 range)
- RobustScaler (IQR-based, outlier-resistant)

#### Outlier Detection & Treatment
- IQR method
- Z-score method
- Isolation Forest
- Treatment: cap (winsorize), remove, replace with median

### ⚙️ **Feature Engineering**
- Interaction features (multiplicative)
- Polynomial features (configurable degree)
- DateTime features (year, month, day, hour, weekday, cyclical encoding)
- Text features (length, word count, character stats)
- Auto feature generation with smart selection

### 🤖 **Model Quick-Eval**
Sanity check your data with fast model training:
- Random Forest
- Gradient Boosting
- Linear Regression/Logistic Regression
- Neural Network (MLP)
- Cross-validation metrics (k-fold)
- Performance: RMSE/MAE/R² (regression), Accuracy/F1/AUC (classification)

### 💾 **Pipeline Management**
- Save/load preprocessing pipelines
- Export formats: Joblib (.pkl), JSON, YAML
- Replay pipelines on new datasets
- Audit trail with timestamps

### 📊 **Reports & Visualization**
- Auto-generate HTML/Markdown reports
- Summary of operations
- Before/after comparisons
- Comprehensive logging

### 🔄 **UX Features**
- **Undo/Redo** operations
- **One-click Auto Clean** with smart defaults
- Progress bars for long operations
- Drag-and-drop file loading (PyQt6)
- Non-blocking UI with threading
- Memory-efficient operations

---

## 📦 Installation

### 1. Clone Repository
```bash
git clone https://github.com/yourusername/data-cleaning-pro.git
cd data-cleaning-pro
```

### 2. Create Virtual Environment (Recommended)
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Optional: Install Additional ML Libraries
```bash
# For XGBoost/LightGBM support
pip install xgboost lightgbm

# For TensorFlow/Keras
pip install tensorflow

# For PyTorch
pip install torch
```

---

## 🚀 Quick Start

### Option 1: PyQt6 Desktop App (Recommended)
```bash
python run_app.py
```
or
```bash
python src/gui/main_window.py
```

### Option 2: Streamlit Web App
```bash
streamlit run src/gui/streamlit_app.py
```

### Option 3: Programmatic Usage
```python
from src.core.data_loader import DataLoader
from src.core.profiler import DataProfiler
from src.core.cleaner import DataCleaner

# Load data
loader = DataLoader()
df = loader.load_file('examples/sample_data.csv')

# Profile
profiler = DataProfiler(df)
profile = profiler.generate_full_profile()

# Clean
cleaner = DataCleaner(df)
cleaner.handle_missing(method='median')
cleaner.encode_categorical(columns=['category'], method='onehot')
cleaner.scale_features(method='standard')

# Get cleaned data
cleaned_df = cleaner.df

# Save
loader.save_file(cleaned_df, 'output/cleaned_data.csv')
```

---

## 📖 Usage Guide

### Desktop App (PyQt6) Workflow

1. **Load Data**
   - Click "📁 Open" button or File → Open File
   - Supports drag-and-drop
   - Auto-detects encoding and delimiter

2. **Explore Data**
   - View data in "Data Preview" tab
   - Generate profile in "Profile" tab
   - Check operation history in "Operations Log"

3. **Clean Data**
   - Use right panel tabs for specific operations:
     - **Missing Values**: Select method and columns
     - **Encoding**: Choose encoding strategy
     - **Scaling**: Normalize/standardize features
     - **Outliers**: Detect and handle outliers
     - **Features**: Create new features

4. **Auto Clean (Recommended for Beginners)**
   - Click "✨ Auto Clean" button
   - Applies smart defaults based on data profile
   - Shows summary of operations

5. **Evaluate Data Quality**
   - Tools → Evaluate Models
   - Select target column and task type
   - View cross-validation metrics

6. **Save & Export**
   - File → Save File (CSV, Parquet, Excel)
   - File → Export Pipeline (for reproducibility)
   - Tools → Generate Report (HTML summary)

### Web App (Streamlit) Workflow

1. Upload file via sidebar
2. Navigate tabs: Data Preview → Profile → Cleaning → Features → Model Eval
3. Use expandable sections for each operation
4. Click "Apply" buttons to execute
5. Download cleaned data or pipeline from sidebar

---

## 📂 Project Structure

```
data-cleaning-pro/
├── src/
│   ├── core/                  # Core functionality
│   │   ├── data_loader.py     # Multi-format file loading
│   │   ├── profiler.py        # Data profiling & statistics
│   │   ├── cleaner.py         # Cleaning operations
│   │   ├── feature_engineer.py # Feature engineering
│   │   ├── pipeline_manager.py # Pipeline save/load
│   │   └── model_evaluator.py  # Quick model evaluation
│   ├── gui/
│   │   ├── main_window.py     # PyQt6 desktop app
│   │   └── streamlit_app.py   # Streamlit web app
│   └── utils/
│       ├── logger.py          # Logging utilities
│       ├── report_generator.py # HTML/Markdown reports
│       └── validators.py      # Data validators
├── tests/                     # Unit tests
│   ├── test_loader.py
│   ├── test_cleaner.py
│   └── test_pipeline.py
├── examples/                  # Example data & demos
│   ├── sample_data.csv
│   ├── demo_pipeline.py
│   └── sample_pipeline.pkl
├── docs/
│   └── ARCHITECTURE.md        # Architecture details
├── requirements.txt
├── setup.py
├── README.md
└── run_app.py                 # Main entry point
```

---

## 🧪 Testing

Run tests:
```bash
pytest tests/
```

With coverage:
```bash
pytest tests/ --cov=src --cov-report=html
```

---

## 📊 Example Dataset

A sample dataset is included in `examples/sample_data.csv` with:
- 1000 rows
- Mixed data types (numeric, categorical, datetime)
- Missing values (~15%)
- Outliers
- High-cardinality features

Perfect for testing all features of the app.

---

## 🔧 Configuration

### Customize Cleaning Defaults

Edit `src/core/cleaner.py` → `auto_clean()` method to change default behaviors:

```python
def auto_clean(self, target_col=None, aggressive=False):
    # Modify thresholds, methods, etc.
    threshold = 0.7 if aggressive else 0.8  # Missing data threshold
    # ... rest of implementation
```

### Memory Optimization for Large Files

In `src/core/data_loader.py`:

```python
loader = DataLoader(chunk_size=50000)  # Adjust chunk size
df = loader.load_file('large_file.csv', use_chunking=True)
```

---

## 🎯 Use Cases

### 1. Quick Data Exploration
```bash
# Load → Profile → Generate Report
# ~2 minutes to understand your data
```

### 2. Reproducible Preprocessing
```python
# Create pipeline on train data
cleaner.handle_missing(method='median')
cleaner.scale_features()

# Save pipeline
pipeline_manager.save_pipeline(pipeline, 'preprocessing.pkl')

# Apply to test data later
test_df = pipeline_manager.apply_pipeline(test_df)
```

### 3. ML Model Readiness Check
```bash
# Use Model Quick-Eval to verify data is ML-ready
# Check if features have predictive power
# Identify data quality issues
```

---

## 🤝 Contributing

Contributions welcome! Please:
1. Fork the repository
2. Create a feature branch
3. Add tests for new features
4. Submit a pull request

---

## 📝 License

MIT License - feel free to use in commercial projects.

---

## 🐛 Known Issues & Roadmap

### Known Issues
- Very large files (>5GB) may require chunking for all operations
- Some Unicode characters may not display correctly in PyQt6 table
- Isolation Forest outlier detection is slow on large datasets

### Roadmap
- [ ] Add support for Apache Arrow for faster operations
- [ ] Implement Dask for truly big data
- [ ] Add more visualization options (plotly, bokeh)
- [ ] Support for time series specific preprocessing
- [ ] AutoML integration for hyperparameter tuning
- [ ] Cloud storage support (S3, GCS, Azure Blob)
- [ ] Real-time collaboration features

---

## 📧 Support

For issues, questions, or feature requests:
- Open an issue on GitHub
- Email: support@datacleaningpro.com
- Documentation: https://docs.datacleaningpro.com

---

## 🌟 Acknowledgments

Built with:
- **pandas** - Data manipulation
- **scikit-learn** - ML algorithms
- **PyQt6** - Desktop GUI
- **Streamlit** - Web interface
- **pyarrow** - High-performance file I/O

---

## 📚 Citation

If you use this tool in your research, please cite:

```bibtex
@software{data_cleaning_pro,
  title = {Data Cleaning Pro: ML Preprocessing Tool},
  author = {Your Name},
  year = {2024},
  url = {https://github.com/yourusername/data-cleaning-pro}
}
```

---

**Happy Cleaning! 🧹✨**