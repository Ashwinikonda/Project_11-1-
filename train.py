import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import pickle

# Load dataset (IMPORTANT: change path)
df = pd.read_csv("Customer Purchasing Behaviors.csv")

# Convert categorical
df['region'] = df['region'].astype('category').cat.codes

# Features
X = df[['annual_income', 'purchase_amount', 'purchase_frequency', 'loyalty_score']]

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Model
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans.fit(X_scaled)

# Save model + scaler
pickle.dump(kmeans, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))

print("✅ Model saved successfully")