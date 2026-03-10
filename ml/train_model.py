import sqlite3
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import mean_absolute_error, r2_score

# Paths
DB_PATH = os.path.join(os.path.dirname(__file__), "..", "flights.db")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "flight_price_model.pkl")
ENCODERS_PATH = os.path.join(os.path.dirname(__file__), "label_encoders.pkl")

def train_model():
    print("Connecting to database...")
    if not os.path.exists(DB_PATH):
        print(f"Error: Database {DB_PATH} not found!")
        return

    conn = sqlite3.connect(DB_PATH)
    
    # Load dataset
    print("Loading data for training (this may take a few seconds)...")
    # To keep training fast and memory efficient, we can sample the dataset or train on all of it
    query = """
    SELECT airline, source_city, departure_time, stops, arrival_time, destination_city, class, duration, days_left, price 
    FROM flights
    """
    df = pd.read_sql_query(query, conn)
    conn.close()

    print(f"Loaded {len(df)} records. Preprocessing...")

    # Dictionary to save our label encoders so we can encode user inputs during inference
    label_encoders = {}
    
    categorical_columns = ['airline', 'source_city', 'departure_time', 'stops', 'arrival_time', 'destination_city', 'class']
    
    for col in categorical_columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le

    # Features (X) and Target (y)
    X = df.drop(columns=['price'])
    y = df['price']

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Random Forest Regressor (this may take a few minutes)...")
    # N_estimators = 50 for speed right now, can be increased for more accuracy
    model = RandomForestRegressor(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
    
    model.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"Mean Absolute Error: ₹{mae:.2f}")
    print(f"R-squared Score: {r2:.4f}")

    # Save the model and encoders
    print(f"Saving model to {MODEL_PATH}...")
    joblib.dump(model, MODEL_PATH)
    joblib.dump(label_encoders, ENCODERS_PATH)
    
    print("Training pipeline completed!")

if __name__ == "__main__":
    train_model()
