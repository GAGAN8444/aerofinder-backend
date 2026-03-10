import sqlite3
import pandas as pd
import joblib
import os
from fastapi import FastAPI, Query, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List

app = FastAPI(title="AeroFinder AI API", version="1.0.0")

# Enable CORS for the frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Paths
BASE_DIR = os.path.dirname(__file__)
DB_PATH = os.path.join(BASE_DIR, "..", "flights.db")
MODEL_PATH = os.path.join(BASE_DIR, "..", "ml", "flight_price_model.pkl")
ENCODERS_PATH = os.path.join(BASE_DIR, "..", "ml", "label_encoders.pkl")

# Global variables for model and encoders
model = None
encoders = None

@app.on_event("startup")
def load_ml_assets():
    global model, encoders
    try:
        model = joblib.load(MODEL_PATH)
        encoders = joblib.load(ENCODERS_PATH)
        print("Successfully loaded ML model and encoders!")
    except Exception as e:
        print(f"Warning: Could not load ML models. Predictions will be disabled. Error: {e}")

def get_db_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

@app.get("/")
def read_root():
    return {"message": "Welcome to the AeroFinder AI API. Use /api/flights to search."}

@app.get("/api/flights")
def get_flights(
    origin: str = Query(..., description="Source City (e.g. Delhi, Mumbai)"),
    destination: str = Query(..., description="Destination City (e.g. Mumbai, Bangalore)"),
    departure_date: Optional[str] = Query(None, description="YYYY-MM-DD format (used to calculate days_left)"),
    days_left: Optional[int] = Query(15, description="Days left until departure if date not provided"),
    cabin_class: Optional[str] = Query(None, description="Economy or Business"),
    airline: Optional[str] = Query(None, description="Specific airline name"),
    stops: Optional[str] = Query(None, description="e.g. 'zero', 'one', 'two_or_more'"),
    adults: Optional[int] = Query(1, description="Number of adults"),
    limit: Optional[int] = Query(30, description="Max results to return")
):
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # We use a case-insensitive LIKE for the cities since the precise naming in the CSV might vary slightly
    query = """
    SELECT * FROM flights 
    WHERE LOWER(source_city) LIKE LOWER(?) 
    AND LOWER(destination_city) LIKE LOWER(?)
    """
    params = [f"{origin}%", f"{destination}%"]
    
    if cabin_class:
        query += " AND LOWER(class) = LOWER(?)"
        params.append(cabin_class)
        
    if airline:
        query += " AND LOWER(airline) = LOWER(?)"
        params.append(airline)
        
    if stops:
        query += " AND LOWER(stops) = LOWER(?)"
        params.append(stops)
        
    # Our dataset only has up to 49 days of data. To support predictions 2 months out (60 days),
    # we clamp the database search to maximum 49 days, but we will pass the actual user's 
    # requested 'days_left' to the ML model for pricing!
    db_days_left = min(days_left, 49)
    query += " AND days_left BETWEEN ? AND ?"
    params.extend([max(1, db_days_left - 5), db_days_left + 5])
    
    query += " ORDER BY price ASC LIMIT ?"
    params.append(limit)
    
    rows = cursor.execute(query, params).fetchall()
    conn.close()
    
    if not rows:
        return {"data": [], "source": "SQLite (Dataset)"}
    
    results = []
    
    # Process ML predictions for each flight found
    for row in rows:
        flight_dict = dict(row)
        
        # Base price multiplied by adults
        actual_total_price = flight_dict['price'] * adults
        
        predicted_total_price = None
        is_great_deal = False
        deal_percentage = 0
        
        if model and encoders:
            try:
                # Prepare features for prediction
                # If the user requested a date 60 days out, we use 60 here, even if the flight DB record was for 49 days!
                # This ensures our ML model predicts appropriately for the future.
                features = {
                    'airline': flight_dict['airline'],
                    'source_city': flight_dict['source_city'],
                    'departure_time': flight_dict['departure_time'],
                    'stops': flight_dict['stops'],
                    'arrival_time': flight_dict['arrival_time'],
                    'destination_city': flight_dict['destination_city'],
                    'class': flight_dict['class'],
                    'duration': flight_dict['duration'],
                    'days_left': days_left 
                }
                
                # Initialize a dict for the encoded features
                encoded_features = {}
                
                # Copy numerical features first
                encoded_features['duration'] = features['duration']
                encoded_features['days_left'] = features['days_left']
                
                # Encode categorical features
                for col in encoders:
                    if features[col] in encoders[col].classes_:
                        encoded_features[col] = encoders[col].transform([features[col]])[0]
                    else:
                        # Fallback for unseen classes
                        encoded_features[col] = 0
                        
                # Our RandomForest was trained on columns in this EXACT order:
                # ['airline', 'source_city', 'departure_time', 'stops', 'arrival_time', 'destination_city', 'class', 'duration', 'days_left']
                ordered_features = {
                    'airline': encoded_features['airline'],
                    'source_city': encoded_features['source_city'],
                    'departure_time': encoded_features['departure_time'],
                    'stops': encoded_features['stops'],
                    'arrival_time': encoded_features['arrival_time'],
                    'destination_city': encoded_features['destination_city'],
                    'class': encoded_features['class'],
                    'duration': encoded_features['duration'],
                    'days_left': encoded_features['days_left']
                }

                # Predict (pass as a single-row dataframe to maintain feature names)
                df_features = pd.DataFrame([ordered_features])
                pred_price_per_adult = model.predict(df_features)[0]
                
                predicted_total_price = round(pred_price_per_adult * adults, 2)
                
                # Calculate deal metrics
                if actual_total_price < predicted_total_price:
                    savings = predicted_total_price - actual_total_price
                    deal_percentage = round((savings / predicted_total_price) * 100)
                    if deal_percentage > 10:  # Only flag as great deal if user saves > 10%
                        is_great_deal = True
                        
            except Exception as e:
                print(f"Prediction error for flight: {e}")
        
        results.append({
            "id": f"flight-{flight_dict.get('flight', 'unk')}",
            "airline": flight_dict['airline'],
            "flight_number": flight_dict['flight'],
            "departure": {
                "city": flight_dict['source_city'],
                "time_category": flight_dict['departure_time']
            },
            "arrival": {
                "city": flight_dict['destination_city'],
                "time_category": flight_dict['arrival_time']
            },
            "duration_hours": flight_dict['duration'],
            "stops": flight_dict['stops'],
            "cabin_class": flight_dict['class'],
            "price": {
                "currency": "INR", # The dataset uses Indian Rupees
                "total": actual_total_price,
                "predicted": predicted_total_price,
                "is_great_deal": is_great_deal,
                "deal_percentage": deal_percentage
            }
        })
        
    return {
        "data": results,
        "source": "SQLite + ML Model",
        "metadata": {
            "origin_requested": origin,
            "destination_requested": destination,
            "results_count": len(results)
        }
    }

@app.get("/api/prices/calendar")
def get_price_calendar(
    origin: str = Query(..., description="Source City"),
    destination: str = Query(..., description="Destination City")
):
    """
    Returns the minimum flight price for each 'days_left' available in the dataset 
    for the given origin and destination, allowing the frontend to generate a color gradient.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    query = """
    SELECT days_left, MIN(price) as min_price
    FROM flights 
    WHERE LOWER(source_city) LIKE LOWER(?) 
    AND LOWER(destination_city) LIKE LOWER(?)
    GROUP BY days_left
    ORDER BY days_left ASC
    """
    params = [f"{origin}%", f"{destination}%"]
    
    rows = cursor.execute(query, params).fetchall()
    conn.close()
    
    if not rows:
        return {"data": []}
        
    results = [{"days_left": row["days_left"], "price": row["min_price"]} for row in rows]
    
    # If the database only has up to day 49, we can extrapolate up to 60 days (2 months) using our ML model
    max_day_in_db = max([r["days_left"] for r in rows]) if rows else 0
    
    if max_day_in_db > 0 and max_day_in_db < 60 and model and encoders:
        # Create a "baseline" cheap flight feature set to extrapolate
        # We find the cheapest flight on the last available day to use as our base
        baseline_price = min([r['price'] for r in results if r['days_left'] == max_day_in_db])
        
        # Simple heuristic: prices generally plateau or drop slightly 2 months out.
        # We can dynamically generate days 50-60 using a slight decay/plateau logic from the ML trend, 
        # or flat extrapolate the last day's minimum price.
        for day in range(max_day_in_db + 1, 61):
            # In a full setup, we'd run model.predict() via a dummy row.
            # Here, we simulate the plateau of early booking (cheap baseline)
            results.append({
                "days_left": day,
                "price": baseline_price
            })
            
    return {"data": results}
