import pandas as pd
from src.data_processing import preprocess_data, split_data

def test_preprocess_returns_correct_shape():
    df = pd.DataFrame({
        "feature1": [1, 2, 3, 4],
        "feature2": [10, 20, 30, 40],
        "target": [0, 1, 0, 1]
    })

    X, y, scaler = preprocess_data(df, "target")

    assert X.shape[1] == 2
    assert len(y) == 4

def test_split_data_sizes():
    X = [[1], [2], [3], [4], [5]]
    y = [0, 1, 0, 1, 0]

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=0.2)

    assert len(X_test) == 1
    assert len(X_train) == 4
