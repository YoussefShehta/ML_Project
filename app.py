# Run from the project folder with: streamlit run app.py
import sys
from datetime import date

import joblib
import pandas as pd
import streamlit as st

# The K-Means model needs the files in this folder
sys.path.append("src/clustering")
sys.path.append("src/clustering/kmeans")
from shared.features import get_features

st.title("Hotel booking predictor")

# ---------- 1. Choose the models ----------
cancel_model_name = st.selectbox(
    "Cancellation model",
    ["XGBoost_tuned", "RandomForest_tuned", "LogisticRegression_tuned", "XGBoost_PCA", "XGBoost_LDA"],
)
price_model_name = st.selectbox(
    "Price model",
    ["RandomForest", "DecisionTree", "KNN", "LinearRegression"],
)

# ---------- 2. Enter the booking ----------
left, middle, right = st.columns(3)

# Our data covers 2015 to 2017, so predictions for later years are less reliable
arrival = left.date_input("Arrival date", date(2017, 7, 1), max_value=date(2100, 1, 1))
lead_time = left.number_input("Days booked in advance", min_value=0, value=30)
week_nights = left.number_input("Week nights", min_value=0, value=2)
weekend_nights = left.number_input("Weekend nights", min_value=0, value=1)
room = left.selectbox("Room type", ["A", "B", "D", "E", "F", "G", "Other"])
meal = left.selectbox("Meal", ["BB", "HB", "FB", "SC"])
parking = left.number_input("Parking spaces", min_value=0)

adults = middle.number_input("Adults", min_value=0, value=2)
children = middle.number_input("Children", min_value=0)
babies = middle.number_input("Babies", min_value=0)
requests = middle.number_input("Special requests", min_value=0)
repeated_guest = middle.selectbox("Repeat guest (1 = yes)", [0, 1])
old_cancellations = middle.number_input("Previous cancellations", min_value=0)
old_bookings = middle.number_input("Previous completed bookings", min_value=0)

customer = right.selectbox("Customer type", ["Transient", "Transient-Party", "Contract", "Group"])
segment = right.selectbox(
    "Market segment",
    ["Online TA", "Offline TA/TO", "Direct", "Groups", "Corporate", "Complementary", "Aviation"],
)
channel = right.selectbox("Distribution channel", ["TA/TO", "Direct", "Corporate", "GDS"])
deposit = right.selectbox("Deposit", ["No Deposit", "Non Refund", "Refundable"])
agent = right.selectbox("Agent", ["9", "14", "7", "28", "1", "8", "Other"])
company = right.selectbox(
    "Company", ["Unknown", "40", "45", "51", "153", "174", "219", "233", "Other_company"]
)
country = right.selectbox(
    "Country",
    ["PRT", "FRA", "DEU", "GBR", "ESP", "ITA", "BEL", "BRA", "USA", "NLD", "CHE", "Other"],
)
booking_changes = right.number_input("Booking changes", min_value=0)
waiting_days = right.number_input("Days on waiting list", min_value=0)

# ---------- 3. Predict ----------
if st.button("Predict", type="primary"):
    # Week number of the arrival date. In our data, weeks start on Sunday.
    first_day = date(arrival.year, 1, 1)
    days_passed = (arrival - first_day).days
    week_number = (days_passed + first_day.isoweekday() % 7) // 7 + 1

    # One row with the same column names as the training data
    booking = pd.DataFrame([{
        "LeadTime": lead_time,
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": arrival.strftime("%B"),
        "ArrivalDateWeekNumber": week_number,
        "ArrivalDateDayOfMonth": arrival.day,
        "StaysInWeekendNights": weekend_nights,
        "StaysInWeekNights": week_nights,
        "Adults": adults,
        "Children": children,
        "Babies": babies,
        "Meal": meal,
        "Country": country,
        "MarketSegment": segment,
        "DistributionChannel": channel,
        "IsRepeatedGuest": repeated_guest,
        "PreviousCancellations": old_cancellations,
        "PreviousBookingsNotCanceled": old_bookings,
        "ReservedRoomType": room,
        "BookingChanges": booking_changes,
        "DepositType": deposit,
        "Agent": agent,
        "Company": company,
        "DaysInWaitingList": waiting_days,
        "CustomerType": customer,
        "RequiredCarParkingSpaces": parking,
        "TotalOfSpecialRequests": requests,
    }])

    # Cancellation: the model gives a risk between 0 and 1
    cancel_model = joblib.load(f"artifacts/classification_{cancel_model_name}.joblib")
    risk = cancel_model.predict_proba(booking)[0][1]

    # Price per night
    price_model = joblib.load(f"artifacts/regression_{price_model_name}.joblib")
    price = price_model.predict(booking)[0]

    # Customer group: K-Means also needs the price (ADR), so we use the predicted one
    kmeans = joblib.load("artifacts/clustering_KMeans.joblib")
    booking["ADR"] = price
    selected, _ = get_features(booking)
    group = kmeans["model"].predict(kmeans["preprocessor"].transform(selected))[0]

    # ---------- 4. Show the results ----------
    left, middle, right = st.columns(3)
    left.metric("Cancellation", "Likely" if risk >= 0.5 else "Unlikely")
    left.write(f"Risk score: {risk * 100:.0f} / 100")
    middle.metric("Price per night", f"€{price:.2f}")
    right.metric("Customer group", f"Group {group}")

    st.write("Typical booking in this group:")
    columns = ["LeadTime", "TotalGuests", "ADR", "TotalOfSpecialRequests", "cancel_rate_%"]
    st.dataframe(kmeans["profile"].loc[[group], columns])
