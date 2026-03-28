import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

BASE_DIR = r"D:\PFAI\plab05\POSTLAB#5"
train_path = os.path.join(BASE_DIR, "train.csv")
gender_path = os.path.join(BASE_DIR, "gender_submission.csv")

if not os.path.exists(train_path):
    raise FileNotFoundError(f"train.csv not found at: {train_path}")

df = pd.read_csv(train_path)

if os.path.exists(gender_path):
    gender_df = pd.read_csv(gender_path)
else:
    gender_df = None
    print(f"Warning: gender_submission.csv not found at: {gender_path}")

cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked", "Survived"]
df = df[cols].copy()

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Fare"] = df["Fare"].fillna(df["Fare"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df = pd.get_dummies(df, columns=["Sex", "Embarked"], drop_first=True)

X = df.drop("Survived", axis=1).values.astype(np.float32)
y = df["Survived"].values.astype(np.float32)

scaler = StandardScaler()
X = scaler.fit_transform(X).astype(np.float32)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print("Data loaded and preprocessed successfully.")
print("Train shape:", X_train.shape)
print("Test shape:", X_test.shape)

if gender_df is not None:
    print("\nGender submission preview:")
    print(gender_df.head())
    import jax
import jax.numpy as jnp
from jax import grad, jit, lax

X_train = jnp.asarray(X_train)
X_test = jnp.asarray(X_test)
y_train = jnp.asarray(y_train)
y_test = jnp.asarray(y_test)

def sigmoid(z):
    return 1.0 / (1.0 + jnp.exp(-z))

def predict(params, X):
    w, b = params
    return sigmoid(X @ w + b)

def loss_fn(params, X, y):
    preds = predict(params, X)
    eps = 1e-7
    return -jnp.mean(y * jnp.log(preds + eps) + (1 - y) * jnp.log(1 - preds + eps))

loss_grad = grad(loss_fn)
import time

@jit
def train_step(params, X, y, lr):
    grads = loss_grad(params, X, y)
    w, b = params
    dw, db = grads
    new_params = (w - lr * dw, b - lr * db)
    return new_params

def train_jax(X, y, lr=0.01, epochs=100):
    n_features = X.shape[1]
    params = (
        jnp.zeros((n_features,), dtype=jnp.float32),
        jnp.array(0.0, dtype=jnp.float32)
    )

    def body_fn(i, params):
        params = train_step(params, X, y, lr)
        return params

    params = lax.fori_loop(0, epochs, body_fn, params)
    return params

# Warm-up compile outside timing
_ = train_jax(X_train, y_train, lr=0.01, epochs=1)

start_time = time.perf_counter()
params = train_jax(X_train, y_train, lr=0.01, epochs=100)
jax_train_time = time.perf_counter() - start_time

print("\nFast JAX training completed.")
print("JAX training time:", jax_train_time)

@jit
def predict_batch_jit(params, X):
    return predict(params, X)

# Warm-up compile outside timing
_ = predict_batch_jit(params, X_test).block_until_ready()

start_time = time.perf_counter()
probs = predict_batch_jit(params, X_test)
probs.block_until_ready()
jax_pred_time = time.perf_counter() - start_time

print("JAX batch prediction completed.")
print("JAX prediction time:", jax_pred_time)
print("First 10 predictions:", np.array(probs[:10]))
def accuracy(params, X, y):
    preds = predict(params, X)
    pred_labels = (preds >= 0.5).astype(jnp.float32)
    return jnp.mean(pred_labels == y)

acc = accuracy(params, X_test, y_test)

print("\n=== Final JAX Results ===")
print("Accuracy:", float(acc))
print("Train Time (sec):", jax_train_time)
print("Predict Time (sec):", jax_pred_time)

results = pd.DataFrame({
    "Model": ["Fast JAX"],
    "Accuracy": [float(acc)],
    "Train_Time_Sec": [jax_train_time],
    "Predict_Time_Sec": [jax_pred_time]
})

print("\nResults table:")
print(results)