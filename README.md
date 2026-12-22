# ML-07 — Hotel Booking Cancellation Prediction

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.x-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-2.x-green.svg)
![License](https://img.shields.io/badge/License-MIT-lightgrey.svg)

An end-to-end **supervised binary classification** project predicting hotel booking cancellations at the time of reservation to support capacity planning, dynamic overbooking buffers, and operational interventions.

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [Dataset & Project Overview](#dataset--project-overview)
3. [Project Workflow](#project-workflow)
4. [Key Findings from EDA](#key-findings-from-eda)
5. [Models & Results](#models--results)
6. [Feature Importance & Leakage Prevention](#feature-importance--leakage-prevention)
7. [Error Analysis & Operational Interventions](#error-analysis--operational-interventions)
8. [Using the Saved Model](#using-the-saved-model)
9. [Repository Structure](#repository-structure)
10. [Installation & Usage](#installation--usage)
11. [Limitations](#limitations)
12. [Future Work](#future-work)
13. [Tech Stack](#tech-stack)

---

## Problem Statement
**Domain:** Hospitality  
Hotel cancellations disrupt revenue management, staffing schedules, and room inventory. This project predicts whether an incoming booking will be canceled (`is_canceled = 1`) or honored (`is_canceled = 0`) using **only information available at the time of booking**, enabling hotel teams to:
* Adjust overbooking buffers dynamically by segment and season.
* Target high-risk reservations with tiered deposit policies or confirmation reminders.
* Avoid unnecessary friction for low-risk and repeat guests.

---

## Dataset & Project Overview
* **Dataset:** Hotel Booking Demand (`hotel_bookings.csv`)
* **Source:** [Kaggle — Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)
* **Target Variable:** `is_canceled` (`1` = canceled, `0` = not canceled)
* **Key Feature Groups:**
  * *Booking Timing & Stay:* `lead_time`, `arrival_date_month`, `stays_in_weekend_nights`, `stays_in_week_nights`
  * *Guest & Room Details:* `adults`, `children`, `babies`, `reserved_room_type`, `total_of_special_requests`, `is_repeated_guest`
  * *Commercial & Channel:* `hotel` (City vs. Resort), `deposit_type`, `market_segment`, `customer_type`, `adr` (Average Daily Rate)
  * *Engineered Features:* `total_guests`, `total_nights`, `is_family`, `has_agent`, `has_company`

---

## Project Workflow
1. **Data Ingestion & Quality Inspection:** Inspect shape, data types, missing values, and exact duplicates.
2. **Domain-Specific Cleaning:**
   * Fill missing `children` with `0` and `country` with `"Unknown"`.
   * Convert `agent` and `company` IDs into binary indicators (`has_agent`, `has_company`).
   * Drop invalid rows with `total_guests == 0` or negative `adr`.
3. **Exploratory Data Analysis (EDA):** Analyze cancellation rates across `lead_time` buckets, `hotel` types, `deposit_type`, `market_segment`, `customer_type`, and `total_of_special_requests`.
4. **Data Leakage Prevention & Stratified Split:** Drop post-booking/outcome columns and perform a **stratified 80/20 train/test split** on `is_canceled`.
5. **Preprocessing Pipeline (No PCA):** Build a `scikit-learn` `ColumnTransformer` + `Pipeline` (median imputation + `StandardScaler` for numerics; most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")` for categoricals) fitted strictly inside training folds.
6. **Model Comparison:** Evaluate 4 classifiers using **5-fold Stratified Cross-Validation**.
7. **Evaluation & Persistence:** Evaluate the best pipeline once on the held-out test set, inspect the confusion matrix and top 15 feature importances, and save the full pipeline with `joblib`.

---

## Key Findings from EDA
* **Lead Time (`lead_time`):** Canceled bookings exhibit noticeably longer lead times than honored bookings, with cancellation risk rising sharply in longer lead-time buckets (`91–180d` and `180+d`).
* **Deposit Type (`deposit_type`):** Cancellation behavior differs drastically between `No Deposit`, `Non Refund`, and `Refundable` bookings.
* **Booking Channels (`market_segment` & `hotel`):** Cancellation rates vary significantly across `Online TA`, `Groups`, `Direct`, and `Corporate` segments, as well as between City Hotels and Resort Hotels.
* **Guest Commitment (`total_of_special_requests`):** Guests who make special requests tend to cancel less frequently than those with zero special requests.

---

## Models & Results
All models are evaluated using **5-fold Stratified Cross-Validation** on the training set before a single final evaluation on the held-out 20% test set.

| Model | CV ROC-AUC | CV Precision | CV Recall | CV F1 | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Dummy (Most Frequent)** | `—` | `—` | `—` | `—` | Baseline floor |
| **Logistic Regression** | `—` | `—` | `—` | `—` | Linear baseline (`class_weight="balanced"`) |
| **Random Forest** | `—` | `—` | `—` | `—` | Bagged tree ensemble (`max_depth=16`) |
| **XGBoost** | `—` | `—` | `—` | `—` | Primary candidate (gradient boosted trees) |

> *Run Cell 14 and Cell 16 in `hotel_booking_cancellation.ipynb` and replace `—` with your exact logged CV and held-out test metrics.*

---

## Feature Importance & Leakage Prevention

### Why Leakage Prevention Matters
To ensure the model works in real-world deployment **at the time of booking**, the following columns are strictly excluded:
* `reservation_status` — directly reveals the final outcome (`Canceled`, `Check-Out`, `No-Show`).
* `reservation_status_date` — recorded only after the status changes.
* `assigned_room_type` & `booking_changes` — post-booking updates not guaranteed to be known at initial reservation.

### Why PCA Was Not Used
* **Interpretability:** Hotel operations teams need actionable signals (`lead_time`, `deposit_type`, `market_segment`) rather than abstract principal components.
* **Mixed Data Types:** Most features are categorical, and tree-based ensembles (`Random Forest`, `XGBoost`) handle non-linear interactions natively without PCA.

*(Add your exported top-15 XGBoost feature importance plot here after running Cell 17, e.g., `![Feature Importance](assets/feature_importance.png)`.)*

---

## Error Analysis & Operational Interventions
In hospitality capacity planning, classification errors have **asymmetric business costs**:
* **False Negative (Missed Cancellation):** Results in an unsold room and lost nightly revenue.
* **False Positive (False Alarm):** Can cause overbooking if acted upon aggressively, leading to guest relocation costs and reputational harm.

| Risk Segment | Key Signal | Recommended Operational Intervention |
| :--- | :--- | :--- |
| **Long-Lead High-Risk** | `lead_time > 90 days` + `No Deposit` | Introduce tiered partial deposits or automated confirmation emails 14–30 days pre-arrival. |
| **Online TA Surge** | `market_segment == Online TA` + high risk score | Apply dynamic overbooking buffers by month and segment instead of flat rules. |
| **Zero Special Requests** | `total_of_special_requests == 0` | Send pre-arrival engagement prompts (room preferences, early check-in offers). |
| **Repeat / Low-Risk Guests** | `is_repeated_guest == 1` or low risk score | Protect from overbooking relocation; provide frictionless check-in perks. |

---

## Using the Saved Model
The trained preprocessing + XGBoost pipeline is saved to `hotel_cancellation_xgboost_pipeline.joblib`.

```python
import joblib
import pandas as pd

# Load the complete fitted pipeline
pipeline = joblib.load("hotel_cancellation_xgboost_pipeline.joblib")

# Example: score a single incoming booking (must match training feature columns)
new_booking = pd.DataFrame([{
    # ... populate booking-time columns matching X_train ...
}])

cancel_probability = pipeline.predict_proba(new_booking)[:, 1][0]
prediction = int(cancel_probability >= 0.50)

print(f"Predicted Cancellation Probability: {cancel_probability:.2%}")
print(f"Predicted Class: {'Canceled' if prediction == 1 else 'Not Canceled'}")
