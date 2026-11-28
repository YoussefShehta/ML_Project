import pandas as pd
train_df = pd.read_csv(r"data/train_preprocessed.csv")
test_df = pd.read_csv(r"data/test_preprocessed.csv")

print (train_df['AssignedRoomType'].value_counts())
print (train_df['ReservedRoomType'].value_counts())

print (test_df['AssignedRoomType'].value_counts())
print (test_df['ReservedRoomType'].value_counts())