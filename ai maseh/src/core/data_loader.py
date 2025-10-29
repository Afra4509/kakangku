"""
Data Loader Module - Handles multiple file formats with chunking support
"""
import pandas as pd
import numpy as np
import json
import chardet
from pathlib import Path
from typing import Optional, List, Dict, Tuple
import pyarrow.parquet as pq


class DataLoader:
    """Robust data loader supporting CSV, XLSX, JSON, Parquet with auto-detection"""
    
    SUPPORTED_FORMATS = ['.csv', '.xlsx', '.xls', '.json', '.parquet', '.pq']
    
    def __init__(self, chunk_size: int = 100000):
        self.chunk_size = chunk_size
        self.file_path = None
        self.metadata = {}
        
    def detect_encoding(self, file_path: str, sample_size: int = 10000) -> str:
        """Detect file encoding using chardet"""
        try:
            with open(file_path, 'rb') as f:
                raw_data = f.read(sample_size)
                result = chardet.detect(raw_data)
                return result['encoding'] or 'utf-8'
        except Exception:
            return 'utf-8'
    
    def detect_delimiter(self, file_path: str, encoding: str = 'utf-8') -> str:
        """Detect CSV delimiter"""
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                sample = f.read(4096)
                sniffer = pd.io.common.csv.Sniffer()
                delimiter = sniffer.sniff(sample).delimiter
                return delimiter
        except Exception:
            return ','
    
    def load_file(self, 
                  file_path: str,
                  sample_rows: Optional[int] = None,
                  encoding: Optional[str] = None,
                  delimiter: Optional[str] = None,
                  use_chunking: bool = False) -> pd.DataFrame:
        """
        Load file with auto-detection and optional sampling
        
        Args:
            file_path: Path to file
            sample_rows: Load only N rows (None = all)
            encoding: Force encoding (None = auto-detect)
            delimiter: Force delimiter (None = auto-detect)
            use_chunking: Use chunked reading for large files
            
        Returns:
            DataFrame
        """
        self.file_path = Path(file_path)
        file_ext = self.file_path.suffix.lower()
        
        if file_ext not in self.SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format: {file_ext}")
        
        # Auto-detect encoding for text files
        if encoding is None and file_ext in ['.csv', '.json']:
            encoding = self.detect_encoding(file_path)
        
        # Load based on format
        if file_ext == '.csv':
            return self._load_csv(file_path, sample_rows, encoding, delimiter, use_chunking)
        elif file_ext in ['.xlsx', '.xls']:
            return self._load_excel(file_path, sample_rows)
        elif file_ext == '.json':
            return self._load_json(file_path, sample_rows, encoding)
        elif file_ext in ['.parquet', '.pq']:
            return self._load_parquet(file_path, sample_rows)
    
    def _load_csv(self, file_path: str, sample_rows: Optional[int],
                  encoding: str, delimiter: Optional[str],
                  use_chunking: bool) -> pd.DataFrame:
        """Load CSV with auto-detection"""
        if delimiter is None:
            delimiter = self.detect_delimiter(file_path, encoding)
        
        try:
            if use_chunking and sample_rows is None:
                # Read in chunks
                chunks = []
                for chunk in pd.read_csv(file_path, encoding=encoding,
                                        delimiter=delimiter, chunksize=self.chunk_size,
                                        low_memory=False):
                    chunks.append(chunk)
                df = pd.concat(chunks, ignore_index=True)
            else:
                df = pd.read_csv(file_path, encoding=encoding, delimiter=delimiter,
                                nrows=sample_rows, low_memory=False)
            
            self.metadata['encoding'] = encoding
            self.metadata['delimiter'] = delimiter
            return df
            
        except Exception as e:
            # Fallback: try common encodings
            for enc in ['utf-8', 'latin-1', 'cp1252']:
                try:
                    df = pd.read_csv(file_path, encoding=enc, delimiter=delimiter,
                                    nrows=sample_rows, low_memory=False)
                    self.metadata['encoding'] = enc
                    self.metadata['delimiter'] = delimiter
                    return df
                except:
                    continue
            raise Exception(f"Failed to load CSV: {str(e)}")
    
    def _load_excel(self, file_path: str, sample_rows: Optional[int]) -> pd.DataFrame:
        """Load Excel file"""
        try:
            if sample_rows:
                df = pd.read_excel(file_path, nrows=sample_rows, engine='openpyxl')
            else:
                df = pd.read_excel(file_path, engine='openpyxl')
            return df
        except Exception as e:
            raise Exception(f"Failed to load Excel: {str(e)}")
    
    def _load_json(self, file_path: str, sample_rows: Optional[int],
                   encoding: str) -> pd.DataFrame:
        """Load JSON file"""
        try:
            with open(file_path, 'r', encoding=encoding) as f:
                data = json.load(f)
            
            df = pd.json_normalize(data)
            
            if sample_rows and len(df) > sample_rows:
                df = df.head(sample_rows)
            
            return df
        except Exception as e:
            # Try line-delimited JSON
            try:
                df = pd.read_json(file_path, lines=True, encoding=encoding,
                                 nrows=sample_rows)
                return df
            except:
                raise Exception(f"Failed to load JSON: {str(e)}")
    
    def _load_parquet(self, file_path: str, sample_rows: Optional[int]) -> pd.DataFrame:
        """Load Parquet file"""
        try:
            if sample_rows:
                # Read with pyarrow for efficient sampling
                parquet_file = pq.ParquetFile(file_path)
                df = parquet_file.read(nrows=sample_rows).to_pandas()
            else:
                df = pd.read_parquet(file_path)
            return df
        except Exception as e:
            raise Exception(f"Failed to load Parquet: {str(e)}")
    
    def save_file(self, df: pd.DataFrame, output_path: str, 
                  format: Optional[str] = None) -> None:
        """
        Save DataFrame to file
        
        Args:
            df: DataFrame to save
            output_path: Output file path
            format: Force format (csv, parquet, excel). None = auto from extension
        """
        output_path = Path(output_path)
        
        if format is None:
            format = output_path.suffix.lower().replace('.', '')
        
        if format == 'csv':
            df.to_csv(output_path, index=False, encoding='utf-8')
        elif format in ['parquet', 'pq']:
            df.to_parquet(output_path, index=False, engine='pyarrow')
        elif format in ['xlsx', 'excel']:
            df.to_excel(output_path, index=False, engine='openpyxl')
        else:
            raise ValueError(f"Unsupported save format: {format}")
    
    def get_file_info(self, file_path: str) -> Dict:
        """Get basic file information without loading"""
        file_path = Path(file_path)
        
        info = {
            'name': file_path.name,
            'size_mb': file_path.stat().st_size / (1024 * 1024),
            'format': file_path.suffix,
            'exists': file_path.exists()
        }
        
        return info