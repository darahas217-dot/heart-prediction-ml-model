import joblib

scaler = joblib.load("scaler.pkl")
model = joblib.load("KNN_heart.pkl")
columns = joblib.load("columns.pkl")

print("Saved columns:", list(columns))
print("Scaler feature count:", scaler.n_features_in_)
print("Scaler column names:", getattr(scaler, "feature_names_in_", "Not saved"))
print("Model feature count:", model.n_features_in_)
print("Model column names:", getattr(model, "feature_names_in_", "Not saved"))