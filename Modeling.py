import scipy.io
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
import lightgbm as lgb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.optimizers import Adam


# Data
data = np.array(pd.read_csv("Refined_Data/data_rect_norm.csv"))

# Indexing and target
ind = data[:,0]
x = data[:,1:-1]
y = data[:,-1]
mask = y <= 5
ind = ind[mask]
x = x[mask]
y = y[mask]

# Scaling
scaler = MinMaxScaler()
x = scaler.fit_transform(x)

# Model-stuff
early_stop = EarlyStopping(
    monitor='val_mae',   # metric to watch
    patience=7,
    restore_best_weights=True  # rollback to the best weights
)
seq_ids = np.unique(ind)
sequences = []
targets = []
for sid in seq_ids:
    mask = ind == sid
    seq_x = x[mask]  # shape (seq_len, num_features)
    seq_y = y[mask]  # shape (seq_len,)

    sequences.append(seq_x)
    targets.append(seq_y)

# sequences is a list
X = pad_sequences(sequences, padding='post', dtype='float32')
y = np.array([t[-1] for t in targets], dtype='float32')
num_features = X.shape[2]

# Model
model = Sequential()
model.add(Masking(mask_value=0.0, input_shape=(None, num_features)))
model.add(LSTM(32, dropout=0.4, recurrent_dropout=0.6))
model.add(Dense(1))
optimizer = Adam(learning_rate=0.001)
model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])

# Training
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=49)
history = model.fit(X_train, y_train, epochs=50, batch_size=16, validation_split=0.2, callbacks=[early_stop])

# Plotting
plt.plot(history.history['mae'], label='Train MAE')
plt.plot(history.history['val_mae'], label='Val MAE')
plt.xlabel('Epoch')
plt.ylabel('MAE')
plt.legend()
plt.show()

# Testing
loss, mae = model.evaluate(X_test, y_test, verbose=1)
print("Test MSE:", loss)
print("Test MAE:", mae)