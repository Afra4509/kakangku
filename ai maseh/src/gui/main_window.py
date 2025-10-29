"""
PyQt6 Main Window - Complete GUI Implementation
File: src/gui/main_window.py
"""
import sys
from PyQt6.QtWidgets import *
from PyQt6.QtCore import *
from PyQt6.QtGui import *
import pandas as pd
from pathlib import Path

# Import our modules
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from src.core.data_loader import DataLoader
from src.core.profiler import DataProfiler
from src.core.cleaner import DataCleaner
from src.core.feature_engineer import FeatureEngineer
from src.core.pipeline_manager import PipelineManager
from src.core.model_evaluator import ModelEvaluator
from src.utils.logger import DataCleaningLogger
from src.utils.report_generator import ReportGenerator


class DataCleaningMainWindow(QMainWindow):
    """Main application window"""
    
    def __init__(self):
        super().__init__()
        self.df = None
        self.cleaner = None
        self.profiler = None
        self.loader = DataLoader()
        self.pipeline_manager = PipelineManager()
        self.logger = DataCleaningLogger()
        self.report_gen = ReportGenerator()
        
        self.init_ui()
        
    def init_ui(self):
        """Initialize user interface"""
        self.setWindowTitle("Data Cleaning Pro - ML Preprocessing Tool")
        self.setGeometry(100, 100, 1400, 900)
        
        # Create menu bar
        self.create_menu_bar()
        
        # Main widget and layout
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        layout = QVBoxLayout(main_widget)
        
        # Toolbar
        toolbar = self.create_toolbar()
        layout.addWidget(toolbar)
        
        # Splitter for main content
        splitter = QSplitter(Qt.Orientation.Horizontal)
        
        # Left panel - Data preview
        left_panel = self.create_left_panel()
        splitter.addWidget(left_panel)
        
        # Right panel - Operations
        right_panel = self.create_right_panel()
        splitter.addWidget(right_panel)
        
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 1)
        
        layout.addWidget(splitter)
        
        # Status bar
        self.statusBar = QStatusBar()
        self.setStatusBar(self.statusBar)
        self.update_status("Ready")
        
        # Progress bar
        self.progress_bar = QProgressBar()
        self.progress_bar.setVisible(False)
        self.statusBar.addPermanentWidget(self.progress_bar)
    
    def create_menu_bar(self):
        """Create menu bar"""
        menubar = self.menuBar()
        
        # File menu
        file_menu = menubar.addMenu("&File")
        
        open_action = QAction("&Open File", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_file)
        file_menu.addAction(open_action)
        
        save_action = QAction("&Save File", self)
        save_action.setShortcut("Ctrl+S")
        save_action.triggered.connect(self.save_file)
        file_menu.addAction(save_action)
        
        file_menu.addSeparator()
        
        export_pipeline_action = QAction("Export Pipeline", self)
        export_pipeline_action.triggered.connect(self.export_pipeline)
        file_menu.addAction(export_pipeline_action)
        
        load_pipeline_action = QAction("Load Pipeline", self)
        load_pipeline_action.triggered.connect(self.load_pipeline)
        file_menu.addAction(load_pipeline_action)
        
        file_menu.addSeparator()
        
        exit_action = QAction("E&xit", self)
        exit_action.setShortcut("Ctrl+Q")
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)
        
        # Edit menu
        edit_menu = menubar.addMenu("&Edit")
        
        undo_action = QAction("&Undo", self)
        undo_action.setShortcut("Ctrl+Z")
        undo_action.triggered.connect(self.undo_operation)
        edit_menu.addAction(undo_action)
        
        reset_action = QAction("&Reset to Original", self)
        reset_action.triggered.connect(self.reset_data)
        edit_menu.addAction(reset_action)
        
        # Tools menu
        tools_menu = menubar.addMenu("&Tools")
        
        profile_action = QAction("Generate Profile", self)
        profile_action.triggered.connect(self.generate_profile)
        tools_menu.addAction(profile_action)
        
        auto_clean_action = QAction("Auto Clean", self)
        auto_clean_action.triggered.connect(self.auto_clean)
        tools_menu.addAction(auto_clean_action)
        
        eval_models_action = QAction("Evaluate Models", self)
        eval_models_action.triggered.connect(self.evaluate_models)
        tools_menu.addAction(eval_models_action)
        
        tools_menu.addSeparator()
        
        report_action = QAction("Generate Report", self)
        report_action.triggered.connect(self.generate_report)
        tools_menu.addAction(report_action)
    
    def create_toolbar(self):
        """Create toolbar"""
        toolbar = QToolBar()
        toolbar.setIconSize(QSize(24, 24))
        
        # Open button
        open_btn = QPushButton("📁 Open")
        open_btn.clicked.connect(self.open_file)
        toolbar.addWidget(open_btn)
        
        toolbar.addSeparator()
        
        # Undo button
        undo_btn = QPushButton("↶ Undo")
        undo_btn.clicked.connect(self.undo_operation)
        toolbar.addWidget(undo_btn)
        
        # Reset button
        reset_btn = QPushButton("🔄 Reset")
        reset_btn.clicked.connect(self.reset_data)
        toolbar.addWidget(reset_btn)
        
        toolbar.addSeparator()
        
        # Auto clean button
        auto_clean_btn = QPushButton("✨ Auto Clean")
        auto_clean_btn.clicked.connect(self.auto_clean)
        toolbar.addWidget(auto_clean_btn)
        
        return toolbar
    
    def create_left_panel(self):
        """Create left panel with data preview"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Tab widget for different views
        self.tab_widget = QTabWidget()
        
        # Data preview tab
        self.data_table = QTableWidget()
        self.tab_widget.addTab(self.data_table, "Data Preview")
        
        # Profile tab
        self.profile_text = QTextEdit()
        self.profile_text.setReadOnly(True)
        self.tab_widget.addTab(self.profile_text, "Profile")
        
        # Log tab
        self.log_text = QTextEdit()
        self.log_text.setReadOnly(True)
        self.tab_widget.addTab(self.log_text, "Operations Log")
        
        layout.addWidget(self.tab_widget)
        
        # Info label
        self.info_label = QLabel("No data loaded")
        layout.addWidget(self.info_label)
        
        return panel
    
    def create_right_panel(self):
        """Create right panel with operations"""
        panel = QWidget()
        layout = QVBoxLayout(panel)
        
        # Operations tabs
        ops_tabs = QTabWidget()
        
        # Missing values tab
        missing_widget = self.create_missing_widget()
        ops_tabs.addTab(missing_widget, "Missing Values")
        
        # Encoding tab
        encoding_widget = self.create_encoding_widget()
        ops_tabs.addTab(encoding_widget, "Encoding")
        
        # Scaling tab
        scaling_widget = self.create_scaling_widget()
        ops_tabs.addTab(scaling_widget, "Scaling")
        
        # Outliers tab
        outlier_widget = self.create_outlier_widget()
        ops_tabs.addTab(outlier_widget, "Outliers")
        
        # Feature Engineering tab
        feature_widget = self.create_feature_widget()
        ops_tabs.addTab(feature_widget, "Features")
        
        layout.addWidget(ops_tabs)
        
        return panel
    
    def create_missing_widget(self):
        """Create missing values handling widget"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        layout.addWidget(QLabel("<b>Handle Missing Values</b>"))
        
        # Method selection
        self.missing_method = QComboBox()
        self.missing_method.addItems([
            'mean', 'median', 'mode', 'knn', 'forward_fill', 
            'backward_fill', 'drop_rows', 'drop_cols'
        ])
        layout.addWidget(QLabel("Method:"))
        layout.addWidget(self.missing_method)
        
        # Column selection
        self.missing_cols = QListWidget()
        self.missing_cols.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        layout.addWidget(QLabel("Columns (empty = auto):"))
        layout.addWidget(self.missing_cols)
        
        # Apply button
        apply_btn = QPushButton("Apply")
        apply_btn.clicked.connect(self.apply_missing_handler)
        layout.addWidget(apply_btn)
        
        layout.addStretch()
        return widget
    
    def create_encoding_widget(self):
        """Create encoding widget"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        layout.addWidget(QLabel("<b>Encode Categorical</b>"))
        
        self.encoding_method = QComboBox()
        self.encoding_method.addItems(['onehot', 'label', 'frequency', 'target'])
        layout.addWidget(QLabel("Method:"))
        layout.addWidget(self.encoding_method)
        
        self.encoding_cols = QListWidget()
        self.encoding_cols.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        layout.addWidget(QLabel("Columns:"))
        layout.addWidget(self.encoding_cols)
        
        apply_btn = QPushButton("Apply")
        apply_btn.clicked.connect(self.apply_encoding)
        layout.addWidget(apply_btn)
        
        layout.addStretch()
        return widget
    
    def create_scaling_widget(self):
        """Create scaling widget"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        layout.addWidget(QLabel("<b>Scale Features</b>"))
        
        self.scaling_method = QComboBox()
        self.scaling_method.addItems(['standard', 'minmax', 'robust'])
        layout.addWidget(QLabel("Method:"))
        layout.addWidget(self.scaling_method)
        
        self.scaling_cols = QListWidget()
        self.scaling_cols.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        layout.addWidget(QLabel("Columns (empty = all numeric):"))
        layout.addWidget(self.scaling_cols)
        
        apply_btn = QPushButton("Apply")
        apply_btn.clicked.connect(self.apply_scaling)
        layout.addWidget(apply_btn)
        
        layout.addStretch()
        return widget
    
    def create_outlier_widget(self):
        """Create outlier handling widget"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        layout.addWidget(QLabel("<b>Handle Outliers</b>"))
        
        self.outlier_method = QComboBox()
        self.outlier_method.addItems(['iqr', 'zscore', 'isolation_forest'])
        layout.addWidget(QLabel("Detection:"))
        layout.addWidget(self.outlier_method)
        
        self.outlier_action = QComboBox()
        self.outlier_action.addItems(['cap', 'remove', 'replace_median'])
        layout.addWidget(QLabel("Action:"))
        layout.addWidget(self.outlier_action)
        
        apply_btn = QPushButton("Apply")
        apply_btn.clicked.connect(self.apply_outlier_handler)
        layout.addWidget(apply_btn)
        
        layout.addStretch()
        return widget
    
    def create_feature_widget(self):
        """Create feature engineering widget"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        layout.addWidget(QLabel("<b>Feature Engineering</b>"))
        
        # Auto engineer button
        auto_feat_btn = QPushButton("Auto Engineer Features")
        auto_feat_btn.clicked.connect(self.auto_engineer_features)
        layout.addWidget(auto_feat_btn)
        
        layout.addWidget(QLabel("Manual Operations:"))
        
        # Interactions
        interact_btn = QPushButton("Create Interactions")
        interact_btn.clicked.connect(self.create_interactions)
        layout.addWidget(interact_btn)
        
        # Polynomial
        poly_btn = QPushButton("Create Polynomial (degree=2)")
        poly_btn.clicked.connect(self.create_polynomial)
        layout.addWidget(poly_btn)
        
        layout.addStretch()
        return widget
    
    # ========== Action Handlers ==========
    
    def open_file(self):
        """Open file dialog"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Open Data File", "", 
            "Data Files (*.csv *.xlsx *.json *.parquet);;All Files (*)"
        )
        
        if file_path:
            self.load_data(file_path)
    
    def load_data(self, file_path):
        """Load data from file"""
        try:
            self.update_status("Loading file...")
            self.show_progress(0, 100)
            
            # Load with loader
            self.df = self.loader.load_file(file_path)
            
            self.show_progress(50, 100)
            
            # Initialize cleaner
            self.cleaner = DataCleaner(self.df)
            
            # Update UI
            self.update_data_table()
            self.update_column_lists()
            self.update_info_label()
            
            self.show_progress(100, 100)
            self.update_status(f"Loaded: {file_path}")
            self.hide_progress()
            
            self.logger.log_operation("load_data", {"file": file_path, "shape": self.df.shape})
            
        except Exception as e:
            self.show_error(f"Failed to load file: {str(e)}")
            self.hide_progress()
    
    def update_data_table(self):
        """Update data preview table"""
        if self.df is None:
            return
        
        # Show first 1000 rows for performance
        df_display = self.df.head(1000)
        
        self.data_table.setRowCount(len(df_display))
        self.data_table.setColumnCount(len(df_display.columns))
        self.data_table.setHorizontalHeaderLabels(df_display.columns.tolist())
        
        for i in range(len(df_display)):
            for j in range(len(df_display.columns)):
                value = str(df_display.iloc[i, j])
                self.data_table.setItem(i, j, QTableWidgetItem(value))
    
    def update_column_lists(self):
        """Update column selection lists"""
        if self.df is None:
            return
        
        columns = self.df.columns.tolist()
        
        # Update all column lists
        for list_widget in [self.missing_cols, self.encoding_cols, self.scaling_cols]:
            list_widget.clear()
            list_widget.addItems(columns)
    
    def update_info_label(self):
        """Update info label"""
        if self.df is None:
            self.info_label.setText("No data loaded")
        else:
            text = f"Rows: {len(self.df):,} | Columns: {len(self.df.columns)} | "
            text += f"Missing: {self.df.isna().sum().sum():,} ({self.df.isna().sum().sum() / (len(self.df) * len(self.df.columns)) * 100:.2f}%)"
            self.info_label.setText(text)
    
    def apply_missing_handler(self):
        """Apply missing value handling"""
        if self.cleaner is None:
            self.show_error("No data loaded")
            return
        
        method = self.missing_method.currentText()
        selected_items = self.missing_cols.selectedItems()
        columns = [item.text() for item in selected_items] if selected_items else None
        
        try:
            self.update_status(f"Applying missing value handling: {method}")
            self.cleaner.handle_missing(columns=columns, method=method)
            self.df = self.cleaner.df
            self.update_data_table()
            self.update_info_label()
            self.add_log_entry(f"Missing values handled: {method}")
            self.update_status("Missing values handled successfully")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def apply_encoding(self):
        """Apply encoding"""
        if self.cleaner is None:
            self.show_error("No data loaded")
            return
        
        method = self.encoding_method.currentText()
        selected_items = self.encoding_cols.selectedItems()
        columns = [item.text() for item in selected_items]
        
        if not columns:
            self.show_error("Please select columns to encode")
            return
        
        try:
            self.update_status(f"Encoding: {method}")
            self.cleaner.encode_categorical(columns=columns, method=method)
            self.df = self.cleaner.df
            self.update_data_table()
            self.update_column_lists()
            self.add_log_entry(f"Encoding applied: {method} on {len(columns)} columns")
            self.update_status("Encoding completed")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def apply_scaling(self):
        """Apply scaling"""
        if self.cleaner is None:
            self.show_error("No data loaded")
            return
        
        method = self.scaling_method.currentText()
        selected_items = self.scaling_cols.selectedItems()
        columns = [item.text() for item in selected_items] if selected_items else None
        
        try:
            self.update_status(f"Scaling: {method}")
            self.cleaner.scale_features(columns=columns, method=method)
            self.df = self.cleaner.df
            self.update_data_table()
            self.add_log_entry(f"Scaling applied: {method}")
            self.update_status("Scaling completed")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def apply_outlier_handler(self):
        """Apply outlier handling"""
        if self.cleaner is None:
            self.show_error("No data loaded")
            return
        
        method = self.outlier_method.currentText()
        action = self.outlier_action.currentText()
        
        try:
            self.update_status(f"Handling outliers: {method}/{action}")
            self.cleaner.handle_outliers(method=method, action=action)
            self.df = self.cleaner.df
            self.update_data_table()
            self.update_info_label()
            self.add_log_entry(f"Outliers handled: {method}/{action}")
            self.update_status("Outliers handled")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def auto_engineer_features(self):
        """Auto engineer features"""
        if self.df is None:
            self.show_error("No data loaded")
            return
        
        try:
            self.update_status("Auto engineering features...")
            engineer = FeatureEngineer(self.df)
            engineer.auto_engineer()
            self.df = engineer.df
            self.cleaner.df = self.df
            self.update_data_table()
            self.update_column_lists()
            self.add_log_entry(f"Auto-engineered {len(engineer.created_features)} features")
            self.update_status("Feature engineering completed")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def create_interactions(self):
        """Create interaction features"""
        if self.df is None:
            self.show_error("No data loaded")
            return
        
        try:
            engineer = FeatureEngineer(self.df)
            engineer.create_interactions()
            self.df = engineer.df
            self.cleaner.df = self.df
            self.update_data_table()
            self.update_column_lists()
            self.add_log_entry(f"Created interaction features")
            self.update_status("Interactions created")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def create_polynomial(self):
        """Create polynomial features"""
        if self.df is None:
            self.show_error("No data loaded")
            return
        
        # Get numeric columns
        numeric_cols = self.df.select_dtypes(include=['number']).columns[:5].tolist()
        
        if not numeric_cols:
            self.show_error("No numeric columns found")
            return
        
        try:
            engineer = FeatureEngineer(self.df)
            engineer.create_polynomial(numeric_cols, degree=2)
            self.df = engineer.df
            self.cleaner.df = self.df
            self.update_data_table()
            self.update_column_lists()
            self.add_log_entry(f"Created polynomial features")
            self.update_status("Polynomial features created")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def undo_operation(self):
        """Undo last operation"""
        if self.cleaner is None:
            return
        
        if self.cleaner.undo():
            self.df = self.cleaner.df
            self.update_data_table()
            self.update_info_label()
            self.add_log_entry("Undo operation")
            self.update_status("Undone")
        else:
            self.show_error("Nothing to undo")
    
    def reset_data(self):
        """Reset to original data"""
        if self.cleaner is None:
            return
        
        reply = QMessageBox.question(
            self, "Reset Data",
            "Are you sure you want to reset to original data? All changes will be lost.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No
        )
        
        if reply == QMessageBox.StandardButton.Yes:
            self.cleaner.reset()
            self.df = self.cleaner.df
            self.update_data_table()
            self.update_info_label()
            self.add_log_entry("Reset to original data")
            self.update_status("Data reset")
    
    def auto_clean(self):
        """Auto clean data"""
        if self.cleaner is None:
            self.show_error("No data loaded")
            return
        
        try:
            self.update_status("Auto cleaning...")
            summary = self.cleaner.auto_clean()
            self.df = self.cleaner.df
            self.update_data_table()
            self.update_column_lists()
            self.update_info_label()
            
            msg = "Auto Clean Completed:\n\n" + "\n".join(summary['operations'])
            QMessageBox.information(self, "Auto Clean", msg)
            self.add_log_entry(f"Auto clean completed: {len(summary['operations'])} operations")
            self.update_status("Auto clean completed")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def generate_profile(self):
        """Generate data profile"""
        if self.df is None:
            self.show_error("No data loaded")
            return
        
        try:
            self.update_status("Generating profile...")
            self.profiler = DataProfiler(self.df)
            profile = self.profiler.generate_full_profile()
            
            # Display in profile tab
            profile_text = "=== DATA PROFILE ===\n\n"
            profile_text += "OVERVIEW:\n"
            for key, value in profile['overview'].items():
                profile_text += f"  {key}: {value}\n"
            
            profile_text += "\n\nRECOMMENDATIONS:\n"
            for rec in profile['recommendations'][:10]:
                profile_text += f"  [{rec['severity'].upper()}] {rec['column']}: {rec['message']}\n"
            
            self.profile_text.setText(profile_text)
            self.tab_widget.setCurrentWidget(self.profile_text)
            self.update_status("Profile generated")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def evaluate_models(self):
        """Evaluate models"""
        if self.df is None:
            self.show_error("No data loaded")
            return
        
        # Ask for target column
        target_col, ok = QInputDialog.getItem(
            self, "Select Target", "Target column:", 
            self.df.columns.tolist(), 0, False
        )
        
        if not ok:
            return
        
        # Ask for task type
        task, ok = QInputDialog.getItem(
            self, "Select Task", "Task type:", 
            ['regression', 'classification'], 0, False
        )
        
        if not ok:
            return
        
        try:
            self.update_status("Evaluating models...")
            evaluator = ModelEvaluator(self.df, target_col, task)
            results = evaluator.evaluate_all_models(cv_folds=3)
            
            # Show results
            summary = evaluator.get_summary_report()
            
            # Display in dialog
            dialog = QDialog(self)
            dialog.setWindowTitle("Model Evaluation Results")
            dialog.setGeometry(200, 200, 800, 600)
            layout = QVBoxLayout(dialog)
            
            text_edit = QTextEdit()
            text_edit.setPlainText(summary)
            text_edit.setReadOnly(True)
            layout.addWidget(text_edit)
            
            close_btn = QPushButton("Close")
            close_btn.clicked.connect(dialog.accept)
            layout.addWidget(close_btn)
            
            dialog.exec()
            
            self.add_log_entry(f"Model evaluation completed")
            self.update_status("Model evaluation completed")
        except Exception as e:
            self.show_error(f"Error: {str(e)}")
    
    def save_file(self):
        """Save data to file"""
        if self.df is None:
            self.show_error("No data to save")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Save File", "",
            "CSV (*.csv);;Parquet (*.parquet);;Excel (*.xlsx)"
        )
        
        if file_path:
            try:
                self.loader.save_file(self.df, file_path)
                self.update_status(f"Saved: {file_path}")
                self.logger.log_operation("save_data", {"file": file_path})
            except Exception as e:
                self.show_error(f"Failed to save: {str(e)}")
    
    def export_pipeline(self):
        """Export pipeline"""
        if self.cleaner is None or not self.cleaner.transform_log:
            self.show_error("No pipeline to export")
            return
        
        file_path, _ = QFileDialog.getSaveFileName(
            self, "Export Pipeline", "",
            "Joblib (*.pkl);;YAML (*.yaml);;JSON (*.json)"
        )
        
        if file_path:
            try:
                pipeline = self.pipeline_manager.create_pipeline_from_log(
                    self.cleaner.transform_log
                )
                
                ext = Path(file_path).suffix.lower()
                if ext == '.pkl':
                    format = 'joblib'
                elif ext == '.yaml':
                    format = 'yaml'
                else:
                    format = 'json'
                
                self.pipeline_manager.save_pipeline(pipeline, file_path, format)
                self.update_status(f"Pipeline exported: {file_path}")
            except Exception as e:
                self.show_error(f"Failed to export: {str(e)}")
    
    def load_pipeline(self):
        """Load and apply pipeline"""
        file_path, _ = QFileDialog.getOpenFileName(
            self, "Load Pipeline", "",
            "Pipeline Files (*.pkl *.yaml *.json)"
        )
        
        if file_path:
            try:
                ext = Path(file_path).suffix.lower()
                if ext == '.pkl':
                    format = 'joblib'
                elif ext == '.yaml':
                    format = 'yaml'
                else:
                    format = 'json'
                
                pipeline = self.pipeline_manager.load_pipeline(file_path, format)
                
                if self.df is not None:
                    self.df = self.pipeline_manager.apply_pipeline(self.df, pipeline)
                    self.cleaner.df = self.df
                    self.update_data_table()
                    self.update_info_label()
                    self.add_log_entry(f"Applied pipeline from {file_path}")
                
                self.update_status(f"Pipeline loaded: {file_path}")
            except Exception as e:
                self.show_error(f"Failed to load pipeline: {str(e)}")
    
    def generate_report(self):
        """Generate HTML report"""
        if self.df is None:
            self.show_error("No data to report")
            return
        
        try:
            # Generate profile if not exists
            if self.profiler is None:
                self.profiler = DataProfiler(self.df)
                profile = self.profiler.generate_full_profile()
            else:
                profile = self.profiler.profile
            
            # Generate report
            html_content = self.report_gen.generate_html_report(
                profile,
                self.cleaner.transform_log if self.cleaner else []
            )
            
            # Save report
            file_path, _ = QFileDialog.getSaveFileName(
                self, "Save Report", "data_cleaning_report.html",
                "HTML (*.html)"
            )
            
            if file_path:
                self.report_gen.save_report(html_content, file_path)
                self.update_status(f"Report saved: {file_path}")
                
                # Open in browser
                import webbrowser
                webbrowser.open(file_path)
        except Exception as e:
            self.show_error(f"Failed to generate report: {str(e)}")
    
    def add_log_entry(self, message):
        """Add entry to log"""
        from datetime import datetime
        timestamp = datetime.now().strftime('%H:%M:%S')
        self.log_text.append(f"[{timestamp}] {message}")
    
    def show_progress(self, value, maximum=100):
        """Show progress bar"""
        self.progress_bar.setMaximum(maximum)
        self.progress_bar.setValue(value)
        self.progress_bar.setVisible(True)
        QApplication.processEvents()
    
    def hide_progress(self):
        """Hide progress bar"""
        self.progress_bar.setVisible(False)
    
    def update_status(self, message):
        """Update status bar"""
        self.statusBar.showMessage(message)
    
    def show_error(self, message):
        """Show error dialog"""
        QMessageBox.critical(self, "Error", message)
        self.logger.log_error(message)


def main():
    """Run application"""
    app = QApplication(sys.argv)
    app.setStyle('Fusion')  # Modern look
    window = DataCleaningMainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == '__main__':
    main()