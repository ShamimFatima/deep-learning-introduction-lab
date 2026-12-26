import numpy as np

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
targets = {
    "AND": np.array([0, 0, 0, 1]),
    "XOR": np.array([0, 1, 1, 0])
}

for name, y in targets.items():
    weights = np.zeros(2)
    bias = 0.0

    for _ in range(100):
        for xi, actual in zip(X, y):
            prediction = int(xi @ weights + bias > 0)
            error = actual - prediction
            weights += 0.1 * error * xi
            bias += 0.1 * error

    predictions = (X @ weights + bias > 0).astype(int)
    accuracy = np.mean(predictions == y)

    print(f"{name} accuracy: {accuracy:.2f}")
    print("Predictions:", predictions)

