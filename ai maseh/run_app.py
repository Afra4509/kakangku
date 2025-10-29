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