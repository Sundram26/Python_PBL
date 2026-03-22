import numpy as np
import pandas as pd

np.random.seed(42)
N = 500_000

print("Generating base features...")

# ── Numerical features ────────────────────────────────────────────────────────
speed               = np.random.beta(2, 3, N) * 150           # skewed lower
driver_age          = np.random.randint(18, 81, N).astype(float)
vehicle_age         = np.random.exponential(4, N).clip(0, 20)
traffic_density     = np.random.uniform(0, 100, N)
visibility_distance = np.random.beta(3, 1.5, N) * 500         # skewed higher
reaction_time       = np.random.beta(2, 5, N) * 2.3 + 0.2
road_width          = np.random.uniform(2, 12, N)
braking_distance    = np.random.beta(2, 4, N) * 100

# ── Categorical features ──────────────────────────────────────────────────────
weather_condition = np.random.choice(
    ["Clear", "Rain", "Fog", "Snow"],
    N, p=[0.55, 0.25, 0.12, 0.08]
)
road_condition = np.random.choice(
    ["Dry", "Wet", "Icy", "Damaged"],
    N, p=[0.50, 0.28, 0.12, 0.10]
)
vehicle_type = np.random.choice(
    ["Car", "Bike", "Truck", "Bus"],
    N, p=[0.55, 0.25, 0.12, 0.08]
)
time_of_day = np.random.choice(
    ["Morning", "Afternoon", "Evening", "Night"],
    N, p=[0.25, 0.30, 0.25, 0.20]
)
light_condition = np.random.choice(
    ["Daylight", "Low Light", "Dark"],
    N, p=[0.50, 0.25, 0.25]
)
driver_gender = np.random.choice(["Male", "Female"], N, p=[0.65, 0.35])
area_type     = np.random.choice(["Urban", "Rural", "Highway"], N, p=[0.50, 0.30, 0.20])

# ── Binary features ───────────────────────────────────────────────────────────
seatbelt_used     = np.random.choice([0, 1], N, p=[0.20, 0.80])
helmet_used       = np.random.choice([0, 1], N, p=[0.35, 0.65])
alcohol_involved  = np.random.choice([0, 1], N, p=[0.85, 0.15])
distraction       = np.random.choice([0, 1], N, p=[0.70, 0.30])

print("Computing severity score...")

# ── Severity score (continuous, then discretised) ─────────────────────────────
score = np.zeros(N)

# Speed (strong)
score += (speed / 150) * 3.5

# Alcohol (very strong)
score += alcohol_involved * 2.8

# No seatbelt / helmet
score += (1 - seatbelt_used) * 1.6
score += (1 - helmet_used) * 1.2

# Reaction time
score += (reaction_time - 0.2) / 2.3 * 2.0

# Weather
weather_map = {"Clear": 0.0, "Rain": 0.8, "Fog": 1.4, "Snow": 1.6}
score += np.vectorize(weather_map.get)(weather_condition)

# Road condition
road_map = {"Dry": 0.0, "Wet": 0.6, "Icy": 1.5, "Damaged": 1.0}
score += np.vectorize(road_map.get)(road_condition)

# Vehicle type
vehicle_map = {"Car": 0.0, "Bus": 0.3, "Truck": 0.8, "Bike": 1.4}
score += np.vectorize(vehicle_map.get)(vehicle_type)

# Time of day
time_map = {"Morning": 0.1, "Afternoon": 0.0, "Evening": 0.5, "Night": 1.3}
score += np.vectorize(time_map.get)(time_of_day)

# Light condition
light_map = {"Daylight": 0.0, "Low Light": 0.7, "Dark": 1.5}
score += np.vectorize(light_map.get)(light_condition)

# Distraction
score += distraction * 0.9

# Low visibility
score += ((500 - visibility_distance) / 500) * 1.2

# Driver age extremes (young/old riskier)
age_risk = np.where(driver_age < 25, 0.8,
           np.where(driver_age > 65, 0.7, 0.0))
score += age_risk

# Area type
area_map = {"Urban": 0.2, "Rural": 0.6, "Highway": 1.1}
score += np.vectorize(area_map.get)(area_type)

# Braking distance
score += (braking_distance / 100) * 1.0

# Weak / near-irrelevant: vehicle_age, traffic_density, road_width, driver_gender
score += (vehicle_age / 20) * 0.3
score += (traffic_density / 100) * 0.2
score += ((12 - road_width) / 10) * 0.15
score += np.where(driver_gender == "Male", 0.1, 0.0)

# ── Noise ─────────────────────────────────────────────────────────────────────
score += np.random.normal(0, 1.5, N)

# ── Map score → severity with target distribution ─────────────────────────────
# Percentile-based thresholds preserve the realistic relationships
# while hitting the desired class proportions (65 / 25 / 10)
p65 = np.percentile(score, 65)
p90 = np.percentile(score, 90)

severity = np.where(score < p65, "Minor",
           np.where(score < p90, "Serious", "Fatal"))

print(f"Class distribution:\n{pd.Series(severity).value_counts(normalize=True).round(4)}")

# ── Assemble DataFrame ────────────────────────────────────────────────────────
print("Building DataFrame...")

df = pd.DataFrame({
    "speed":               np.round(speed, 2),
    "driver_age":          driver_age.astype(int),
    "vehicle_age":         np.round(vehicle_age, 1),
    "traffic_density":     np.round(traffic_density, 2),
    "visibility_distance": np.round(visibility_distance, 2),
    "reaction_time":       np.round(reaction_time, 3),
    "road_width":          np.round(road_width, 2),
    "braking_distance":    np.round(braking_distance, 2),
    "weather_condition":   weather_condition,
    "road_condition":      road_condition,
    "vehicle_type":        vehicle_type,
    "time_of_day":         time_of_day,
    "light_condition":     light_condition,
    "driver_gender":       driver_gender,
    "area_type":           area_type,
    "seatbelt_used":       seatbelt_used,
    "helmet_used":         helmet_used,
    "alcohol_involved":    alcohol_involved,
    "distraction":         distraction,
    "severity":            severity,
})

print(f"DataFrame shape: {df.shape}")
print("\nSample rows:")
print(df.head(3).to_string())

output_path = "/mnt/user-data/outputs/accident_dataset_500k.csv"
print(f"\nSaving to {output_path} ...")
df.to_csv(output_path, index=False)
print("Done! File saved successfully.")

# Quick sanity stats
print("\n── Feature stats ──")
print(df.describe(include="all").T[["count","mean","std","min","max"]].to_string())
