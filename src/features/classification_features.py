# Prediction point: the moment the booking is created.
# Only information known at that moment is allowed to prevent leakage.

TARGET = "IsCanceled"

# Known at booking time, numeric (will be scaled)
NUMERIC_FEATURES = [
    "LeadTime", "ArrivalDateYear", "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights",
    "Adults", "Children", "Babies", "IsRepeatedGuest",
    "PreviousCancellations", "PreviousBookingsNotCanceled",  "TotalOfSpecialRequests", 
]

# Known at booking time, categorical (will be encoded)
CATEGORICAL_FEATURES = [
    "ArrivalDateMonth", "Meal", "MarketSegment", "DistributionChannel",
    "ReservedRoomType", "Agent", "Company", "DepositType", "CustomerType",
]

# Dropped because of leakage
LEAKAGE_COLUMNS = [
    "ReservationStatus",         # restates the target
    "ReservationStatusDate",     # set after the outcome
    "AssignedRoomType",          # may be decided after booking
    "BookingChanges",            # accumulates after booking
    "DaysInWaitingList",         # only known once the booking is confirmed
    "RequiredCarParkingSpaces",  # may be decided after booking
    "ADR",                       # may change after booking
    "Country", 
                  
]

# -------------------------------------------
#  Why "Country" may be a potential leakage risk?
# -------------------------------------------

# Antonio, de Almeida & Nunes (the dataset authors) of 
# "An Automated Machine Learning Based Decision Support System to Predict Hotel Booking Cancellations", Data Science Journal, 2019, Section 2.3.2:

# the hotel system filled "Portugal" as the default country, and the real
# country was only confirmed and corrected at check-in. 

# Note: Canceled bookings never reach check-in, so the value can reveal the outcome.
# The study used the same two hotels (H1, H2).