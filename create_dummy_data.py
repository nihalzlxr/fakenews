import pandas as pd

fake_data = {
    'title': ['Fake Vaccine News ' + str(i) for i in range(50)],
    'text': ['Scientists have confirmed that the new vaccine contains an unsafe chemical. ' + str(i) for i in range(50)],
    'subject': ['Politics'] * 50,
    'date': ['2023-01-01'] * 50
}
pd.DataFrame(fake_data).to_csv('Fake.csv', index=False)

true_data = {
    'title': ['Federal Reserve Update ' + str(i) for i in range(50)],
    'text': ['The Federal Reserve raised interest rates by 25 basis points to control inflation. ' + str(i) for i in range(50)],
    'subject': ['Politics'] * 50,
    'date': ['2023-01-01'] * 50
}
pd.DataFrame(true_data).to_csv('True.csv', index=False)
print("Created dummy Fake.csv and True.csv datasets.")
