import time
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split

X, y = load_digits(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X / 16.0,
    y,
    test_size=0.3,
    random_state=0
)

results = []

for size in (100, len(X_train)):
    models = [
        ("LogisticRegression", LogisticRegression(max_iter=2000)),
        ("MLP(64,64)", MLPClassifier(
            hidden_layer_sizes=(64, 64),
            max_iter=500,
            random_state=0
        ))
    ]

    for name, model in models:
        start = time.time()
        model.fit(X_train[:size], y_train[:size])
        elapsed = time.time() - start
        accuracy = model.score(X_test, y_test)

        result = (
            f"{name:20s} train_size={size:4d} "
            f"accuracy={accuracy:.3f} time={elapsed:.2f}s"
        )

        print(result)
        results.append(result)

with open("comparison_results.txt", "w") as file:
    file.write("\n".join(results) + "\n")

print("\nResults saved to comparison_results.txt")
