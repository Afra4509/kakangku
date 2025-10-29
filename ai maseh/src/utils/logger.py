"""
Utility modules: logger.py and report_generator.py
"""

# ============== utils/logger.py ==============
import logging
from pathlib import Path
from datetime import datetime


class DataCleaningLogger:
    """Logger for data cleaning operations"""
    
    def __init__(self, log_dir: str = "logs"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(exist_ok=True)
        
        # Create logger
        self.logger = logging.getLogger('DataCleaning')
        self.logger.setLevel(logging.INFO)
        
        # File handler
        log_file = self.log_dir / f"cleaning_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        fh = logging.FileHandler(log_file)
        fh.setLevel(logging.INFO)
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setLevel(logging.INFO)
        
        # Formatter
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        fh.setFormatter(formatter)
        ch.setFormatter(formatter)
        
        self.logger.addHandler(fh)
        self.logger.addHandler(ch)
    
    def log_operation(self, operation: str, details: dict):
        """Log a cleaning operation"""
        msg = f"{operation}: {details}"
        self.logger.info(msg)
    
    def log_error(self, error: str):
        """Log an error"""
        self.logger.error(error)
    
    def log_warning(self, warning: str):
        """Log a warning"""
        self.logger.warning(warning)


# ============== utils/report_generator.py ==============
from typing import Dict, List
import pandas as pd


class ReportGenerator:
    """Generate HTML/Markdown reports for data cleaning"""
    
    def __init__(self):
        self.sections = []
    
    def generate_html_report(self,
                           profile: Dict,
                           transform_log: List[Dict],
                           model_results: Dict = None) -> str:
        """Generate comprehensive HTML report"""
        
        html = """
<!DOCTYPE html>
<html>
<head>
    <title>Data Cleaning Report</title>
    <style>
        body {
            font-family: Arial, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }
        .container {
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            box-shadow: 0 0 10px rgba(0,0,0,0.1);
        }
        h1 {
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }
        h2 {
            color: #34495e;
            border-bottom: 2px solid #95a5a6;
            padding-bottom: 5px;
            margin-top: 30px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }
        th, td {
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }
        th {
            background-color: #3498db;
            color: white;
        }
        tr:hover {
            background-color: #f5f5f5;
        }
        .metric {
            display: inline-block;
            margin: 10px;
            padding: 15px;
            background-color: #ecf0f1;
            border-radius: 5px;
            min-width: 200px;
        }
        .metric-value {
            font-size: 24px;
            font-weight: bold;
            color: #2c3e50;
        }
        .metric-label {
            font-size: 14px;
            color: #7f8c8d;
        }
        .recommendation {
            padding: 10px;
            margin: 10px 0;
            border-left: 4px solid #3498db;
            background-color: #ecf0f1;
        }
        .severity-high { border-left-color: #e74c3c; }
        .severity-medium { border-left-color: #f39c12; }
        .severity-low { border-left-color: #3498db; }
    </style>
</head>
<body>
    <div class="container">
        <h1>Data Cleaning Report</h1>
        <p>Generated: {timestamp}</p>
        
        <h2>Dataset Overview</h2>
        <div>
            <div class="metric">
                <div class="metric-label">Rows</div>
                <div class="metric-value">{n_rows:,}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Columns</div>
                <div class="metric-value">{n_columns}</div>
            </div>
            <div class="metric">
                <div class="metric-label">Missing %</div>
                <div class="metric-value">{missing_pct:.2f}%</div>
            </div>
            <div class="metric">
                <div class="metric-label">Duplicates</div>
                <div class="metric-value">{n_duplicates:,}</div>
            </div>
        </div>
        
        <h2>Column Details</h2>
        <table>
            <tr>
                <th>Column</th>
                <th>Type</th>
                <th>Missing %</th>
                <th>Unique</th>
                <th>Notes</th>
            </tr>
            {column_rows}
        </table>
        
        <h2>Recommendations</h2>
        {recommendations}
        
        <h2>Transformation Log</h2>
        <table>
            <tr>
                <th>#</th>
                <th>Operation</th>
                <th>Parameters</th>
                <th>Timestamp</th>
            </tr>
            {transform_rows}
        </table>
        
        {model_section}
    </div>
</body>
</html>
"""
        
        # Fill in overview
        overview = profile.get('overview', {})
        column_details = profile.get('columns', [])
        recommendations = profile.get('recommendations', [])
        
        # Generate column rows
        column_rows = ""
        for col in column_details[:50]:  # Limit to 50 columns
            notes = []
            if col['missing_pct'] > 10:
                notes.append(f"High missing: {col['missing_pct']:.1f}%")
            if col['is_numeric'] and 'n_outliers_iqr' in col and col['n_outliers_iqr'] > 0:
                notes.append(f"Outliers: {col['n_outliers_iqr']}")
            
            column_rows += f"""
            <tr>
                <td>{col['name']}</td>
                <td>{col['dtype']}</td>
                <td>{col['missing_pct']:.2f}%</td>
                <td>{col['n_unique']}</td>
                <td>{', '.join(notes)}</td>
            </tr>
            """
        
        # Generate recommendations
        recommendation_html = ""
        for rec in recommendations[:20]:  # Limit to 20
            severity_class = f"severity-{rec['severity']}"
            recommendation_html += f"""
            <div class="recommendation {severity_class}">
                <strong>{rec['column']}</strong>: {rec['message']}
                <br><em>Suggestion: {rec['suggestion']}</em>
            </div>
            """
        
        # Generate transform log
        transform_rows = ""
        for i, log in enumerate(transform_log):
            params_str = str(log.get('params', {}))[:100]
            transform_rows += f"""
            <tr>
                <td>{i+1}</td>
                <td>{log['operation']}</td>
                <td>{params_str}</td>
                <td>{str(log.get('timestamp', ''))[:19]}</td>
            </tr>
            """
        
        # Generate model section if available
        model_section = ""
        if model_results:
            model_section = "<h2>Model Evaluation Results</h2>"
            for model_name, metrics in model_results.items():
                if 'error' not in metrics:
                    if metrics.get('task') == 'regression':
                        model_section += f"""
                        <div class="metric">
                            <div class="metric-label">{model_name.upper()}</div>
                            <div class="metric-value">RMSE: {metrics.get('test_rmse', 0):.4f}</div>
                            <div class="metric-label">R²: {metrics.get('test_r2', 0):.4f}</div>
                        </div>
                        """
                    else:
                        model_section += f"""
                        <div class="metric">
                            <div class="metric-label">{model_name.upper()}</div>
                            <div class="metric-value">Accuracy: {metrics.get('test_accuracy', 0):.4f}</div>
                            <div class="metric-label">F1: {metrics.get('test_f1', 0):.4f}</div>
                        </div>
                        """
        
        # Fill template
        html = html.format(
            timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            n_rows=overview.get('n_rows', 0),
            n_columns=overview.get('n_columns', 0),
            missing_pct=overview.get('missing_pct', 0),
            n_duplicates=overview.get('n_duplicates', 0),
            column_rows=column_rows,
            recommendations=recommendation_html,
            transform_rows=transform_rows,
            model_section=model_section
        )
        
        return html
    
    def generate_markdown_report(self,
                               profile: Dict,
                               transform_log: List[Dict]) -> str:
        """Generate Markdown report"""
        
        md = "# Data Cleaning Report\n\n"
        md += f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        
        # Overview
        overview = profile.get('overview', {})
        md += "## Dataset Overview\n\n"
        md += f"- **Rows**: {overview.get('n_rows', 0):,}\n"
        md += f"- **Columns**: {overview.get('n_columns', 0)}\n"
        md += f"- **Missing Data**: {overview.get('missing_pct', 0):.2f}%\n"
        md += f"- **Duplicates**: {overview.get('n_duplicates', 0):,}\n\n"
        
        # Recommendations
        recommendations = profile.get('recommendations', [])
        if recommendations:
            md += "## Recommendations\n\n"
            for rec in recommendations[:10]:
                md += f"- **{rec['column']}** ({rec['severity']}): {rec['message']}\n"
                md += f"  - *Suggestion*: {rec['suggestion']}\n"
        
        # Transform log
        md += "\n## Transformation Log\n\n"
        for i, log in enumerate(transform_log):
            md += f"{i+1}. **{log['operation']}**\n"
            md += f"   - Parameters: {log.get('params', {})}\n"
            md += f"   - Timestamp: {str(log.get('timestamp', ''))[:19]}\n\n"
        
        return md
    
    def save_report(self, content: str, filepath: str):
        """Save report to file"""
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(content)