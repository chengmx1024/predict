"""
Unit tests for predict module.
"""
import unittest
from predict import LinearPredictor


class TestLinearPredictor(unittest.TestCase):
    """Test cases for LinearPredictor class."""
    
    def setUp(self):
        """Set up test predictor."""
        self.predictor = LinearPredictor()
    
    def test_initialization(self):
        """Test predictor initialization."""
        self.assertIsNone(self.predictor.slope)
        self.assertIsNone(self.predictor.intercept)
        self.assertFalse(self.predictor.is_trained)
    
    def test_train_simple_linear(self):
        """Test training with simple linear data."""
        x_values = [1, 2, 3, 4, 5]
        y_values = [3, 5, 7, 9, 11]  # y = 2x + 1
        
        self.predictor.train(x_values, y_values)
        
        self.assertTrue(self.predictor.is_trained)
        self.assertAlmostEqual(self.predictor.slope, 2.0)
        self.assertAlmostEqual(self.predictor.intercept, 1.0)
    
    def test_predict_after_training(self):
        """Test prediction after training."""
        x_values = [1, 2, 3]
        y_values = [2, 4, 6]  # y = 2x
        
        self.predictor.train(x_values, y_values)
        
        self.assertAlmostEqual(self.predictor.predict(4), 8.0)
        self.assertAlmostEqual(self.predictor.predict(5), 10.0)
    
    def test_predict_without_training(self):
        """Test that prediction fails without training."""
        with self.assertRaises(RuntimeError):
            self.predictor.predict(5)
    
    def test_train_empty_lists(self):
        """Test training with empty lists."""
        with self.assertRaises(ValueError):
            self.predictor.train([], [])
    
    def test_train_mismatched_lengths(self):
        """Test training with mismatched input lengths."""
        with self.assertRaises(ValueError):
            self.predictor.train([1, 2, 3], [1, 2])
    
    def test_train_same_x_values(self):
        """Test training with all same x values."""
        with self.assertRaises(ValueError):
            self.predictor.train([5, 5, 5], [1, 2, 3])


if __name__ == '__main__':
    unittest.main()
