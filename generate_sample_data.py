"""
generate_sample_data.py — Generate sample flight price data matching the
Kaggle Flight Price dataset schema for demonstration purposes.
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N = 10683

airlines = ["IndiGo", "Air India", "Jet Airways", "SpiceJet", "Vistara",
            "Air Asia", "GoAir", "Multiple carriers", "Jet Airways Business",
            "Vistara Premium economy", "Trujet", "Multiple carriers Premium economy"]
airline_weights = [0.24, 0.12, 0.15, 0.07, 0.05, 0.03, 0.04, 0.08, 0.005, 0.005, 0.005, 0.005]
# Normalize
airline_weights = [w / sum(airline_weights) for w in airline_weights]

sources = ["Banglore", "Kolkata", "Delhi", "Chennai", "Mumbai"]
source_weights = [0.30, 0.15, 0.35, 0.08, 0.12]

destinations = ["New Delhi", "Banglore", "Cochin", "Kolkata", "Delhi", "Hyderabad"]
dest_weights = [0.30, 0.15, 0.25, 0.10, 0.10, 0.10]

stops_options = ["non-stop", "1 stop", "2 stops", "3 stops", "4 stops"]
stops_weights = [0.30, 0.35, 0.27, 0.06, 0.02]

add_info_options = ["No info", "In-flight meal not included", "No check-in baggage included",
                    "1 Long layover", "Change airports", "Business class"]
add_info_weights = [0.78, 0.12, 0.06, 0.02, 0.01, 0.01]

data = []
for i in range(N):
    airline = np.random.choice(airlines, p=airline_weights)
    source = np.random.choice(sources, p=source_weights)
    dest = np.random.choice([d for d in destinations if d != source],
                            p=[w/sum([dest_weights[j] for j,d in enumerate(destinations) if d != source])
                               for j, (d, w) in enumerate(zip(destinations, dest_weights)) if d != source])
    
    month = np.random.choice([3, 4, 5, 6], p=[0.20, 0.25, 0.30, 0.25])
    day = np.random.randint(1, 29)
    date_str = f"{day}/{month:02d}/2019"
    
    dep_h = np.random.randint(0, 24)
    dep_m = np.random.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
    dep_time = f"{dep_h:02d}:{dep_m:02d}"
    
    stops = np.random.choice(stops_options, p=stops_weights)
    stops_num = stops_options.index(stops)
    
    dur_h = max(1, int(np.random.normal(2 + stops_num * 4, 2)))
    dur_m = np.random.choice([0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55])
    if dur_h > 0 and dur_m > 0:
        duration = f"{dur_h}h {dur_m}m"
    elif dur_h > 0:
        duration = f"{dur_h}h"
    else:
        duration = f"{dur_m}m"
    
    arr_h = (dep_h + dur_h) % 24
    arr_m = (dep_m + dur_m) % 60
    arrival_time = f"{arr_h:02d}:{arr_m:02d}"
    
    # Generate route
    airport_codes = {"Banglore": "BLR", "Kolkata": "CCU", "Delhi": "DEL", "New Delhi": "DEL",
                     "Chennai": "MAA", "Mumbai": "BOM", "Cochin": "COK", "Hyderabad": "HYD"}
    route_parts = [airport_codes.get(source, "XXX")]
    if stops_num > 0:
        intermediate = ["BLR", "DEL", "BOM", "MAA", "CCU", "HYD", "COK", "LKO", "NAG", "IXR", "BBI"]
        for _ in range(stops_num):
            route_parts.append(np.random.choice(intermediate))
    route_parts.append(airport_codes.get(dest, "XXX"))
    route = " → ".join(route_parts)
    
    add_info = np.random.choice(add_info_options, p=add_info_weights)
    
    # Price model
    base = 3000
    airline_premium = {"Jet Airways Business": 45000, "Vistara Premium economy": 5000,
                       "Vistara": 3000, "Jet Airways": 4000, "Air India": 3500,
                       "Multiple carriers Premium economy": 4500, "Multiple carriers": 3500}.get(airline, 0)
    stops_cost = stops_num * 1500
    duration_cost = (dur_h * 60 + dur_m) * 5
    month_factor = {3: 0.9, 4: 1.0, 5: 1.1, 6: 1.2}.get(month, 1.0)
    
    price = int((base + airline_premium + stops_cost + duration_cost) * month_factor + np.random.normal(0, 800))
    price = max(1000, price)
    
    data.append([airline, date_str, source, dest, route, dep_time, arrival_time,
                 duration, stops, add_info, price])

df = pd.DataFrame(data, columns=["Airline", "Date_of_Journey", "Source", "Destination",
                                  "Route", "Dep_Time", "Arrival_Time", "Duration",
                                  "Total_Stops", "Additional_Info", "Price"])

# Add one row with NaN (to match original)
df.loc[9039, "Route"] = np.nan
df.loc[9039, "Total_Stops"] = np.nan

os.makedirs("data", exist_ok=True)
df.to_excel("data/Data_Train.xlsx", index=False)
print(f"Generated data/Data_Train.xlsx: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"Price stats: mean={df['Price'].mean():.0f}, median={df['Price'].median():.0f}, std={df['Price'].std():.0f}")
