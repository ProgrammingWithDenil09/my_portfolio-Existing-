
# Testing Documentation
## AI-Powered Predictive Healthcare Dashboard

### 1. Introduction
This document describes the testing process performed for the AI-Powered Predictive Healthcare Dashboard.

The system uses Machine Learning to analyze patient health parameters and predict the possibility of heart disease.

### 2. Testing Objectives
- Verify that the prediction service works correctly.
- Check whether patient input data is processed correctly.
- Verify the prediction output.
- Check class probabilities.
- Ensure the application handles valid input data.

### 3. Testing Environment

| Component | Technology |
|---|---|
| Programming Language | Python |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model | Trained Classification Model |
| Environment | Python Virtual Environment |
| Operating System | Windows |

### 4. Test Cases

| Test ID | Test Description | Expected Result |
|---|---|---|
| TC01 | Import prediction service | Module imports successfully |
| TC02 | Provide valid patient data | Prediction is generated |
| TC03 | Check prediction class | Output is Class 0 or Class 1 |
| TC04 | Check class probabilities | Probabilities are returned |
| TC05 | Check probability values | Values are between 0 and 1 |
| TC06 | Check probability sum | Class probabilities total approximately 1 |

### 5. Prediction Testing

The prediction service was tested using sample patient information.

Sample input:

```python
patient = {
    'age': 59,
    'sex': 1,
    'cp': 4,
    'trestbps': 138,
    'chol': 271,
    'fbs': 0,
    'restecg': 2,
    'thalach': 182,
    'exang': 0,
    'oldpeak': 0,
    'slope': 1,
    'ca': 0,
    'thal': 3
}
```

Expected output format:

```python
{
    'prediction': 0,
    'class_0_probability': 0.0,
    'class_1_probability': 0.0
}
```

Note: Probability values above are placeholders. Actual values depend on the trained model.

### 6. Model Evaluation

The dataset was divided into training and testing sets.

- Training data: 70%
- Testing data: 30%

The model was evaluated using classification metrics and prediction results.

### 7. Testing Conclusion

The prediction service successfully generated predictions for the tested sample input and returned class probabilities.

Further testing can be performed using additional patient records, invalid inputs, and different test scenarios.

### 8. Important Medical Disclaimer

This project is developed for educational and demonstration purposes only. Its predictions must not be considered a substitute for professional medical diagnosis or treatment.