# predict

A simple Python prediction module implementing linear regression for making predictions based on training data.

## Features

- Simple linear regression predictor
- Easy-to-use API
- No external dependencies (pure Python)
- Comprehensive test coverage

## Installation

No installation required - this is a standalone Python module.

## Usage

```python
from predict import LinearPredictor

# Create predictor instance
predictor = LinearPredictor()

# Train with your data
x_train = [1, 2, 3, 4, 5]
y_train = [3, 5, 7, 9, 11]
predictor.train(x_train, y_train)

# Make predictions
result = predictor.predict(6)
print(f"Prediction for x=6: {result}")
```

## Running the Example

```bash
python predict.py
```

## Running Tests

```bash
python test_predict.py
```

## API Reference

### LinearPredictor

**Methods:**

- `train(x_values, y_values)`: Train the predictor with input/output pairs
- `predict(x_value)`: Predict output for a given input value

## License

MIT
