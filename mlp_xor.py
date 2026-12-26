import numpy as np
from sklearn.neural_network import MLPClassifier

X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([0, 1, 1, 0])

network = MLPClassifier(
    hidden_layer_sizes=(8,),
    activation="tanh",
    solver="lbfgs",
    max_iter=2000,
    random_state=1
)

network.fit(X, y)

print("Weight matrix shapes:", [w.shape for w in network.coefs_])
print("Actual values:", y)
print("Predictions:", network.predict(X))
print("XOR accuracy:", network.score(X, y))
