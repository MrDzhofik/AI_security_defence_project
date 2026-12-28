import joblib
import numpy as np

model = joblib.load("model.pt")

# 1) Проверка типа
print("type:", type(model))  # должно быть MLPClassifier

# 2) Проверка типов внутренних весов
print("coefs_[0] type:", type(model.coefs_[0]))
print("intercepts_[0] type:", type(model.intercepts_[0]))
# ОЖИДАЕТСЯ: <class 'numpy.ndarray'>
# Если <class 'torch.Tensor'> — проблема

# 3) Пробный inference на случайных данных
X = np.random.rand(4, 784).astype(np.float32)
try:
    pred = model.predict(X)
    print("predict OK:", pred)
except Exception as e:
    print("predict FAILED:", type(e).__name__, e)