"""
Streamlit App - Web-based Alternative GUI
File: src/gui/streamlit_app.py

Run with: streamlit run src/gui/streamlit_app.py
"""
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add parent to path
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.core.data_loader import DataLoader
from src.core.profiler import DataProfiler
from src.core.cleaner import DataCleaner
from src.core.feature_engineer import FeatureEngineer
from src.core.pipeline_manager import PipelineManager
from src.core.model_evaluator import ModelEvaluator
from src.utils.report_generator import ReportGenerator


# Page config
st.set_page_config(
    page_title="Data Cleaning Pro",
    page_icon="🧹",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'original_df' not in st.session_state:
    st.session_state.original_df = None
if 'cleaner' not in st.session_state:
    st.session_state.cleaner = None
if 'profiler' not in st.session_state:
    st.session_state.profiler = None
if 'history' not in st.session_state:
    st.session_state.history = []


def main():
    st.title("🧹 Data Cleaning Pro - ML Preprocessing Tool")
    st.markdown("Professional data cleaning and preprocessing for ML/AI developers")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Operations")
        
        # File upload
        st.subheader("📁 Load Data")
        uploaded_file = st.file_uploader(
            "Choose a file",
            type=['csv', 'xlsx', 'json', 'parquet'],
            help="Upload CSV, Excel, JSON, or Parquet files"
        )
        
        if uploaded_file is not None:
            load_data(uploaded_file)
        
        st.divider()
        
        # Quick actions
        if st.session_state.df is not None:
            st.subheader("⚡ Quick Actions")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("🔄 Reset", use_container_width=True):
                    reset_data()
            
            with col2:
                if st.button("↶ Undo", use_container_width=True):
                    undo_operation()
            
            if st.button("✨ Auto Clean", use_container_width=True, type="primary"):
                auto_clean()
            
            st.divider()
            
            # Export options
            st.subheader("💾 Export")
            
            col1, col2 = st.columns(2)
            
            with col1:
                if st.button("Save CSV", use_container_width=True):
                    csv = st.session_state.df.to_csv(index=False)
                    st.download_button(
                        "⬇️ Download",
                        csv,
                        "cleaned_data.csv",
                        "text/csv"
                    )
            
            with col2:
                if st.button("Export Pipeline", use_container_width=True):
                    export_pipeline()
    
    # Main content
    if st.session_state.df is None:
        st.info("👆 Please upload a data file to get started")
        
        # Show example
        st.markdown("### ✨ Features")
        cols = st.columns(3)
        
        with cols[0]:
            st.markdown("**🔍 Data Profiling**")
            st.markdown("- Column statistics\n- Missing data analysis\n- Correlation matrix\n- Auto recommendations")
        
        with cols[1]:
            st.markdown("**🛠️ Cleaning Tools**")
            st.markdown("- Missing value imputation\n- Encoding (one-hot, label, target)\n- Scaling (standard, minmax, robust)\n- Outlier detection & handling")
        
        with cols[2]:
            st.markdown("**⚙️ Feature Engineering**")
            st.markdown("- Interactions & polynomials\n- DateTime features\n- Text features\n- Auto feature generation")
    
    else:
        # Tabs for different views
        tab1, tab2, tab3, tab4, tab5 = st.tabs([
            "📊 Data Preview", 
            "📈 Profile", 
            "🛠️ Cleaning", 
            "⚙️ Features",
            "🤖 Model Eval"
        ])
        
        with tab1:
            show_data_preview()
        
        with tab2:
            show_profile()
        
        with tab3:
            show_cleaning_ops()
        
        with tab4:
            show_feature_ops()
        
        with tab5:
            show_model_eval()


def load_data(uploaded_file):
    """Load uploaded file"""
    try:
        with st.spinner("Loading data..."):
            # Save temporarily
            temp_path = Path("/tmp") / uploaded_file.name
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            # Load
            loader = DataLoader()
            df = loader.load_file(str(temp_path))
            
            st.session_state.df = df
            st.session_state.original_df = df.copy()
            st.session_state.cleaner = DataCleaner(df)
            st.session_state.profiler = None
            
            st.success(f"✅ Loaded {len(df):,} rows × {len(df.columns)} columns")
            st.rerun()
    
    except Exception as e:
        st.error(f"Error loading file: {str(e)}")


def show_data_preview():
    """Show data preview tab"""
    df = st.session_state.df
    
    st.subheader("📊 Data Preview")
    
    # Stats
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Rows", f"{len(df):,}")
    with col2:
        st.metric("Columns", len(df.columns))
    with col3:
        missing = df.isna().sum().sum()
        missing_pct = missing / (len(df) * len(df.columns)) * 100
        st.metric("Missing", f"{missing:,} ({missing_pct:.1f}%)")
    with col4:
        dupes = df.duplicated().sum()
        st.metric("Duplicates", f"{dupes:,}")
    
    st.divider()
    
    # Preview options
    col1, col2 = st.columns([3, 1])
    
    with col1:
        view_option = st.radio(
            "View",
            ["Head", "Tail", "Sample", "Full"],
            horizontal=True
        )
    
    with col2:
        n_rows = st.number_input("Rows", min_value=5, max_value=1000, value=100, step=50)
    
    # Show data
    if view_option == "Head":
        st.dataframe(df.head(n_rows), use_container_width=True)
    elif view_option == "Tail":
        st.dataframe(df.tail(n_rows), use_container_width=True)
    elif view_option == "Sample":
        st.dataframe(df.sample(min(n_rows, len(df))), use_container_width=True)
    else:
        st.dataframe(df, use_container_width=True)
    
    # Column info
    with st.expander("📋 Column Information"):
        col_info = pd.DataFrame({
            'Type': df.dtypes,
            'Missing': df.isna().sum(),
            'Missing %': (df.isna().sum() / len(df) * 100).round(2),
            'Unique': df.nunique()
        })
        st.dataframe(col_info, use_container_width=True)


def show_profile():
    """Show profiling tab"""
    st.subheader("📈 Data Profile")
    
    if st.button("Generate Profile", type="primary"):
        with st.spinner("Generating profile..."):
            profiler = DataProfiler(st.session_state.df)
            profile = profiler.generate_full_profile()
            st.session_state.profiler = profiler
    
    if st.session_state.profiler:
        profile = st.session_state.profiler.profile
        
        # Overview
        st.markdown("### 📊 Overview")
        overview = profile['overview']
        
        cols = st.columns(4)
        cols[0].metric("Rows", f"{overview['n_rows']:,}")
        cols[1].metric("Columns", overview['n_columns'])
        cols[2].metric("Missing %", f"{overview['missing_pct']:.2f}%")
        cols[3].metric("Memory (MB)", f"{overview['memory_usage_mb']:.2f}")
        
        st.divider()
        
        # Recommendations
        st.markdown("### 💡 Recommendations")
        recommendations = profile['recommendations']
        
        if recommendations:
            for rec in recommendations[:10]:
                severity_emoji = {
                    'high': '🔴',
                    'medium': '🟡',
                    'low': '🟢'
                }
                
                with st.container():
                    st.markdown(f"{severity_emoji.get(rec['severity'], '⚪')} **{rec['column']}** - {rec['message']}")
                    st.caption(f"💡 {rec['suggestion']}")
        else:
            st.info("No recommendations - data looks good!")
        
        st.divider()
        
        # Correlations
        if profile['correlations']['available']:
            st.markdown("### 🔗 High Correlations")
            high_corr = profile['correlations']['high_correlations']
            
            if high_corr:
                corr_df = pd.DataFrame(high_corr)
                st.dataframe(corr_df, use_container_width=True)
            else:
                st.info("No high correlations found")


def show_cleaning_ops():
    """Show cleaning operations"""
    st.subheader("🛠️ Data Cleaning")
    
    df = st.session_state.df
    cleaner = st.session_state.cleaner
    
    # Missing values
    with st.expander("🔧 Missing Values", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            method = st.selectbox(
                "Method",
                ['mean', 'median', 'mode', 'knn', 'forward_fill', 'backward_fill', 'drop_rows', 'drop_cols'],
                key='missing_method'
            )
        
        with col2:
            columns = st.multiselect(
                "Columns (empty = auto)",
                df.columns.tolist(),
                key='missing_cols'
            )
        
        if st.button("Apply Missing Handler", key='apply_missing'):
            try:
                cols = columns if columns else None
                cleaner.handle_missing(columns=cols, method=method)
                st.session_state.df = cleaner.df
                st.success(f"✅ Applied: {method}")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    # Encoding
    with st.expander("🏷️ Encoding"):
        col1, col2 = st.columns(2)
        
        with col1:
            enc_method = st.selectbox(
                "Method",
                ['onehot', 'label', 'frequency', 'target'],
                key='enc_method'
            )
        
        with col2:
            enc_cols = st.multiselect(
                "Columns",
                df.columns.tolist(),
                key='enc_cols'
            )
        
        if st.button("Apply Encoding", key='apply_enc'):
            if not enc_cols:
                st.error("Please select columns")
            else:
                try:
                    cleaner.encode_categorical(columns=enc_cols, method=enc_method)
                    st.session_state.df = cleaner.df
                    st.success(f"✅ Applied: {enc_method}")
                    st.rerun()
                except Exception as e:
                    st.error(f"Error: {str(e)}")
    
    # Scaling
    with st.expander("📏 Scaling"):
        scale_method = st.selectbox(
            "Method",
            ['standard', 'minmax', 'robust'],
            key='scale_method'
        )
        
        if st.button("Apply Scaling", key='apply_scale'):
            try:
                cleaner.scale_features(method=scale_method)
                st.session_state.df = cleaner.df
                st.success(f"✅ Applied: {scale_method}")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    # Outliers
    with st.expander("🎯 Outliers"):
        col1, col2 = st.columns(2)
        
        with col1:
            out_method = st.selectbox(
                "Detection",
                ['iqr', 'zscore', 'isolation_forest'],
                key='out_method'
            )
        
        with col2:
            out_action = st.selectbox(
                "Action",
                ['cap', 'remove', 'replace_median'],
                key='out_action'
            )
        
        if st.button("Apply Outlier Handler", key='apply_out'):
            try:
                cleaner.handle_outliers(method=out_method, action=out_action)
                st.session_state.df = cleaner.df
                st.success(f"✅ Applied: {out_method}/{out_action}")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")


def show_feature_ops():
    """Show feature engineering operations"""
    st.subheader("⚙️ Feature Engineering")
    
    if st.button("✨ Auto Engineer Features", type="primary"):
        try:
            with st.spinner("Engineering features..."):
                engineer = FeatureEngineer(st.session_state.df)
                engineer.auto_engineer()
                st.session_state.df = engineer.df
                st.session_state.cleaner.df = engineer.df
                st.success(f"✅ Created {len(engineer.created_features)} features")
                st.rerun()
        except Exception as e:
            st.error(f"Error: {str(e)}")
    
    st.divider()
    
    col1, col2 = st.columns(2)
    
    with col1:
        if st.button("Create Interactions", use_container_width=True):
            try:
                engineer = FeatureEngineer(st.session_state.df)
                engineer.create_interactions()
                st.session_state.df = engineer.df
                st.success("✅ Created interactions")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")
    
    with col2:
        if st.button("Create Polynomial", use_container_width=True):
            try:
                engineer = FeatureEngineer(st.session_state.df)
                numeric_cols = st.session_state.df.select_dtypes(include=['number']).columns[:5].tolist()
                engineer.create_polynomial(numeric_cols, degree=2)
                st.session_state.df = engineer.df
                st.success("✅ Created polynomial features")
                st.rerun()
            except Exception as e:
                st.error(f"Error: {str(e)}")


def show_model_eval():
    """Show model evaluation"""
    st.subheader("🤖 Model Evaluation")
    
    df = st.session_state.df
    
    col1, col2 = st.columns(2)
    
    with col1:
        target_col = st.selectbox("Target Column", df.columns.tolist())
    
    with col2:
        task = st.selectbox("Task", ['regression', 'classification'])
    
    if st.button("Evaluate Models", type="primary"):
        try:
            with st.spinner("Training models..."):
                evaluator = ModelEvaluator(df, target_col, task)
                results = evaluator.evaluate_all_models(cv_folds=3)
                
                st.success("✅ Evaluation completed")
                
                # Show results
                st.markdown("### 📊 Results")
                
                for model_name, metrics in results.items():
                    if 'error' not in metrics:
                        with st.container():
                            st.markdown(f"**{model_name.upper()}**")
                            
                            cols = st.columns(4)
                            
                            if task == 'regression':
                                cols[0].metric("RMSE", f"{metrics['test_rmse']:.4f}")
                                cols[1].metric("MAE", f"{metrics['test_mae']:.4f}")
                                cols[2].metric("R²", f"{metrics['test_r2']:.4f}")
                                cols[3].metric("Time", f"{metrics['train_time']:.2f}s")
                            else:
                                cols[0].metric("Accuracy", f"{metrics['test_accuracy']:.4f}")
                                cols[1].metric("F1", f"{metrics['test_f1']:.4f}")
                                if 'test_auc' in metrics:
                                    cols[2].metric("AUC", f"{metrics['test_auc']:.4f}")
                                cols[3].metric("Time", f"{metrics['train_time']:.2f}s")
                            
                            st.divider()
        
        except Exception as e:
            st.error(f"Error: {str(e)}")


def auto_clean():
    """Auto clean data"""
    try:
        with st.spinner("Auto cleaning..."):
            summary = st.session_state.cleaner.auto_clean()
            st.session_state.df = st.session_state.cleaner.df
            
            st.success("✅ Auto clean completed")
            
            with st.expander("View Operations"):
                for op in summary['operations']:
                    st.write(f"• {op}")
            
            st.rerun()
    
    except Exception as e:
        st.error(f"Error: {str(e)}")


def reset_data():
    """Reset to original data"""
    st.session_state.cleaner.reset()
    st.session_state.df = st.session_state.cleaner.df
    st.success("✅ Data reset")
    st.rerun()


def undo_operation():
    """Undo last operation"""
    if st.session_state.cleaner.undo():
        st.session_state.df = st.session_state.cleaner.df
        st.success("✅ Undone")
        st.rerun()
    else:
        st.warning("Nothing to undo")


def export_pipeline():
    """Export pipeline"""
    try:
        if not st.session_state.cleaner.transform_log:
            st.warning("No pipeline to export")
            return
        
        pipeline_manager = PipelineManager()
        pipeline = pipeline_manager.create_pipeline_from_log(
            st.session_state.cleaner.transform_log
        )
        
        # Export as JSON for download
        import json
        pipeline_dict = {
            'steps': pipeline.steps,
            'metadata': pipeline.metadata
        }
        
        json_str = json.dumps(pipeline_dict, indent=2)
        
        st.download_button(
            "⬇️ Download Pipeline (JSON)",
            json_str,
            "pipeline.json",
            "application/json"
        )
    
    except Exception as e:
        st.error(f"Error: {str(e)}")


if __name__ == '__main__':
    main()