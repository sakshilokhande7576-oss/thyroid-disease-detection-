import pandas as pd

# Load the dataset
data = pd.read_csv("dataset/thyroidDF.csv")

print("\nDataset Information:\n")
print(data.info())

print("\nColumn Names:\n")
print(data.columns)

print("\nMissing Values:\n")
print(data.isnull().sum())


# Remove unnecessary columns
data.drop(["TBG", "patient_id"], axis=1, inplace=True)


# Fill missing values
data["sex"].fillna(data["sex"].mode()[0], inplace=True)
data["TSH"].fillna(data["TSH"].median(), inplace=True)
data["T3"].fillna(data["T3"].median(), inplace=True)
data["TT4"].fillna(data["TT4"].median(), inplace=True)
data["T4U"].fillna(data["T4U"].median(), inplace=True)
data["FTI"].fillna(data["FTI"].median(), inplace=True)


print("\nMissing Values After Cleaning:\n")
print(data.isnull().sum())


from sklearn.preprocessing import LabelEncoder

encoder = LabelEncoder()

for column in data.columns:
    if data[column].dtype == "object":
        data[column] = encoder.fit_transform(data[column])


print("\nDataset After Encoding:\n")
print(data.head())


from sklearn.model_selection import train_test_split


# Separate input and output
X = data.drop("target", axis=1)
y = data["target"]


# SHOW FEATURES USED BY MODEL
print("\nFeatures used by model:")
print(X.columns.tolist())

print("\nNumber of Features:")
print(len(X.columns))


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)


from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# Create model
model = Sequential()

model.add(
    Dense(
        64,
        activation="relu",
        input_shape=(X_train.shape[1],)
    )
)

model.add(Dense(32, activation="relu"))

model.add(
    Dense(
        len(y.unique()),
        activation="softmax"
    )
)


# Compile model
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)


print("\nDeep Learning Model Created Successfully!")


# Train model
history = model.fit(
    X_train,
    y_train,
    epochs=20,
    batch_size=32,
    validation_data=(X_test, y_test)
)


# Test model
loss, accuracy = model.evaluate(
    X_test,
    y_test
)

print("Test Accuracy:", accuracy)


# Save model
model.save("thyroid_model.h5")

print("Model saved successfully!")