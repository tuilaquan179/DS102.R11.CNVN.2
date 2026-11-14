from linear_regression import LinearRegression
import pandas as pd
import numpy as np

def organize_data(data: pd.DataFrame):
    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]

    X = np.array(X)
    y = np.array(y)

    return (X,y)

def convert_month2int(month: str) -> int:
    month_dict = {
        "jan": 1,
        "feb": 2,
        "mar": 3,
        "apr": 4,
        "may": 5,
        "jun": 6,
        "jul": 7,
        "aug": 8,
        "sep": 9,
        "oct": 10,
        "nov": 11,
        "dec": 12
    }
    return month_dict[month]

def convert_date2int(date: str):
    date_dict = {
        "sun": 1,
        "mon": 2,
        "tue": 3,
        "wed": 4,
        "thu": 5,
        "fri": 6,
        "sat": 7 
    }
    return date_dict[date]

def preprocess_data(df: pd.DataFrame):
    df["month"] = df["month"].map(convert_month2int)
    df["day"] = df["day"].map(convert_date2int)
    return df

def remove_collinear_columns(df: pd.DataFrame, threshold: float = 0.75):
    features = df.iloc[:, :-1]
    corr_matrix = features.corr().abs()

    drop_cols = set()
    columns = corr_matrix.columns

    for i in range(len(columns)):
        for j in range(i + 1, len(columns)):
            if corr_matrix.iloc[i, j] > threshold:
                drop_cols.add(columns[j])

    print("Drop cac cot sau:", list(drop_cols))
    df = df.drop(columns=list(drop_cols))
    return df

if __name__ == "__main__":
    data = pd.read_csv(
        r"D:\STUDY\Năm 3\DS102 - TH\Lab3\forestfires.csv"
    )
    data = preprocess_data(data)
    data = remove_collinear_columns(data, threshold=0.75)
    data = data.sample(frac=1, ignore_index=True)

    train_data = data.iloc[:414]
    test_data = data.iloc[414:]

    X_train, y_train = organize_data(train_data)
    X_test, y_test = organize_data(test_data)

    lr_model = LinearRegression()
    lr_model.fit(X_train, y_train)
    y_predicted = lr_model.predict(X_test)
    rmse = lr_model.evaluate(y_test, y_predicted)

    print("The preprocessed rmse is: ", rmse)