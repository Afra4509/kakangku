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