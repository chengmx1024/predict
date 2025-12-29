#!/usr/bin/env python3
"""
Simple prediction module using linear regression.
"""


class LinearPredictor:
    """A simple linear regression predictor."""
    
    def __init__(self):
        """Initialize the predictor."""
        self.slope = None
        self.intercept = None
        self.is_trained = False
    
    def train(self, x_values, y_values):
        """
        Train the predictor using simple linear regression.
        
        Args:
            x_values: List of x (input) values
            y_values: List of y (output) values
        
        Raises:
            ValueError: If inputs are invalid
        """
        if len(x_values) == 0 or len(y_values) == 0:
            raise ValueError("Input lists cannot be empty")
        
        if len(x_values) != len(y_values):
            raise ValueError("x_values and y_values must have the same length")
        
        n = len(x_values)
        
        # Calculate means
        x_mean = sum(x_values) / n
        y_mean = sum(y_values) / n
        
        # Calculate slope and intercept in a single pass
        numerator = 0
        denominator = 0
        for i in range(n):
            x_diff = x_values[i] - x_mean
            y_diff = y_values[i] - y_mean
            numerator += x_diff * y_diff
            denominator += x_diff ** 2
        
        if denominator == 0:
            raise ValueError("Cannot fit line - all x values are the same")
        
        self.slope = numerator / denominator
        self.intercept = y_mean - self.slope * x_mean
        self.is_trained = True
    
    def predict(self, x_value):
        """
        Predict y value for given x value.
        
        Args:
            x_value: Input value to predict for
        
        Returns:
            Predicted y value
        
        Raises:
            RuntimeError: If predictor hasn't been trained
        """
        if not self.is_trained:
            raise RuntimeError("Predictor must be trained before making predictions")
        
        return self.slope * x_value + self.intercept


def main():
    """Example usage of the predictor."""
    # Create and train predictor
    predictor = LinearPredictor()
    
    # Example data: y = 2x + 1
    x_train = [1, 2, 3, 4, 5]
    y_train = [3, 5, 7, 9, 11]
    
    predictor.train(x_train, y_train)
    
    # Make predictions
    print("Linear Predictor Example")
    print("=" * 40)
    print(f"Training data: x={x_train}, y={y_train}")
    print(f"Learned model: y = {predictor.slope:.2f}x + {predictor.intercept:.2f}")
    print()
    
    test_values = [6, 7, 10]
    for x in test_values:
        y_pred = predictor.predict(x)
        print(f"predict({x}) = {y_pred:.2f}")


if __name__ == "__main__":
    main()
