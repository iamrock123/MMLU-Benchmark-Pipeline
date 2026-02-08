
import pytest
from mmlu_pipeline import TemplateManager, InferenceEngine

class TestTemplateManager:
    def test_format_single_no_answer(self):
        example = {
            'question': 'What is 2+2?',
            'choices': ['3', '4', '5', '6'],
            'answer': 1
        }
        res = TemplateManager.format_single(example, include_answer=False)
        assert "Question: What is 2+2?" in res
        assert "A. 3" in res
        assert "B. 4" in res
        assert "Answer:" in res
        assert "Answer: B" not in res

    def test_format_single_with_answer(self):
        example = {
            'question': 'What is 2+2?',
            'choices': ['3', '4', '5', '6'],
            'answer': 1
        }
        res = TemplateManager.format_single(example, include_answer=True)
        assert "Answer: B" in res

    def test_format_few_shot(self):
        examples = [
            {'question': 'Q1', 'choices': ['c1', 'c2'], 'answer': 0},
            {'question': 'Q2', 'choices': ['c3', 'c4'], 'answer': 1}
        ]
        res = TemplateManager.format_few_shot(examples, k=1)
        assert "Question: Q1" in res
        assert "Question: Q2" not in res  # k=1

class MockEngine:
    """Simulates InferenceEngine behavior without loading a model."""
    def get_device_name(self):
        return "Mock Device"

    def get_logits_batch(self, prompts):
        # Always predict 'A' for simplicity, and assume compliant
        return ['A'] * len(prompts), [True] * len(prompts)

class TestEvaluatorLogic:
    def test_evaluation_metrics(self):
        from mmlu_pipeline import Evaluator
        
        # Setup Mock Engine and Evaluator
        engine = MockEngine()
        evaluator = Evaluator()
        
        # Create dummy dataset: 
        # Item 0: Answer=0 -> 'A' (Mock predicts 'A') => Correct
        # Item 1: Answer=1 -> 'B' (Mock predicts 'A') => Incorrect
        # Item 2: Answer=0 -> 'A' (Mock predicts 'A') => Correct
        # Item 3: Answer=3 -> 'D' (Mock predicts 'A') => Incorrect
        dataset = [
            {'question': 'q1', 'choices': ['c1','c2','c3','c4'], 'answer': 0}, # A
            {'question': 'q2', 'choices': ['c1','c2','c3','c4'], 'answer': 1}, # B
            {'question': 'q3', 'choices': ['c1','c2','c3','c4'], 'answer': 0}, # A
            {'question': 'q4', 'choices': ['c1','c2','c3','c4'], 'answer': 3}, # D
        ]
        
        # Run Evaluation
        acc = evaluator.evaluate_subset(engine, dataset, "test_subset", k_shot=0, batch_size=2)
        
        # Verify Accuracy: 2/4 = 0.5
        assert acc == 0.5
        
        # Verify Metrics accumulation
        assert evaluator.total_samples == 4
        assert len(evaluator.all_predictions) == 4
        assert evaluator.all_predictions == ['A', 'A', 'A', 'A']
        
        # Verify Error Analysis (Indices 1 and 3 should be errors)
        errors = evaluator.detailed_errors
        assert len(errors) == 2
        assert errors[0]['index'] == 1
        assert errors[0]['ground_truth'] == 'B'
        assert errors[1]['index'] == 3
        assert errors[1]['ground_truth'] == 'D'

class TestDataIngestion:
    def test_load_subset_success(self):
        from unittest.mock import patch, MagicMock
        from mmlu_pipeline import DataIngestion

        mock_dataset = MagicMock()
        mock_dataset.__len__.return_value = 100
        
        with patch('mmlu_pipeline.load_dataset', return_value=mock_dataset) as mock_load:
            # Case 1: Normal load
            result = DataIngestion.load_subset("test_subset", split="test")
            assert result == mock_dataset
            mock_load.assert_called_with("cais/mmlu", "test_subset", split="test")
            
            # Case 2: With limit
            mock_dataset.select.return_value = "limited_dataset"
            result = DataIngestion.load_subset("test_subset", split="test", limit=10)
            assert result == "limited_dataset"
            mock_dataset.select.assert_called()

    def test_load_subset_failure(self):
        from unittest.mock import patch
        from mmlu_pipeline import DataIngestion

        # Simulate exception (e.g., network error or dataset not found)
        with patch('mmlu_pipeline.load_dataset', side_effect=Exception("Connection Error")):
            result = DataIngestion.load_subset("non_existent_subset")
            assert result is None

class TestBatchInferenceLogic:
    def test_batch_processing_sizing(self):
        """
        Verify that the evaluator correctly chunks the dataset into batches,
        especially when len(dataset) is not a multiple of batch_size.
        """
        from mmlu_pipeline import Evaluator
        
        # Enhanced MockEngine to track batch sizes
        class SpyMockEngine(MockEngine):
            def __init__(self):
                self.batch_sizes_received = []
                
            def get_device_name(self):
                return "Mock Device"

            def get_logits_batch(self, prompts):
                self.batch_sizes_received.append(len(prompts))
                return ['A'] * len(prompts), [True] * len(prompts)

        engine = SpyMockEngine()
        evaluator = Evaluator()
        
        # Create a dataset of 10 items
        dataset = [{'question': f'q{i}', 'choices': ['c']*4, 'answer': 0} for i in range(10)]
        
        # Test Case 1: Batch Size 3 (Expect: 3, 3, 3, 1)
        evaluator.evaluate_subset(engine, dataset, "test_subset", k_shot=0, batch_size=3)
        assert engine.batch_sizes_received == [3, 3, 3, 1]
        
        # Reset
        engine.batch_sizes_received = []
        
        # Test Case 2: Batch Size 5 (Expect: 5, 5)
        evaluator.evaluate_subset(engine, dataset, "test_subset", k_shot=0, batch_size=5)
        assert engine.batch_sizes_received == [5, 5]

class TestHardwareDetection:
    def test_device_detection_logic(self):
        from unittest.mock import patch, MagicMock
        # We need to test InferenceEngine.get_device_name but without loading the model in __init__
        # So we mock the __init__ to do nothing
        
        with patch('mmlu_pipeline.InferenceEngine.__init__', return_value=None):
            from mmlu_pipeline import InferenceEngine
            
            # 1. Test CUDA
            engine = InferenceEngine("dummy")
            engine.device = "cuda"
            with patch('torch.cuda.get_device_name', return_value="NVIDIA Tesla T4"), \
                 patch('torch.cuda.get_device_properties') as mock_props:
                mock_props.return_value.total_memory = 16 * (1024**3) # 16 GB
                name = engine.get_device_name()
                assert "NVIDIA Tesla T4" in name
                assert "16.0 GB VRAM" in name

            # 2. Test CPU
            engine.device = "cpu"
            with patch('platform.processor', return_value="Intel Core i9"):
                name = engine.get_device_name()
                assert "CPU (Intel Core i9)" in name
            
            # 3. Test MPS (Apple Silicon) - Success path
            engine.device = "mps"
            with patch('subprocess.check_output') as mock_sub:
                # 1st call: chip name, 2nd call: memory size
                mock_sub.side_effect = [b"Apple M2 Pro\n", b"17179869184\n"] # 16GB
                name = engine.get_device_name()
                assert "Apple M2 Pro" in name
                assert "16 GB Unified Memory" in name

            # 4. Test MPS - Fallback path
            engine.device = "mps"
            with patch('subprocess.check_output', side_effect=Exception("cmd failed")):
                name = engine.get_device_name()
                assert name == "Apple Silicon (MPS)"
