import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

def train_runs_model(df):
    features = ['season', 'venue', 'batting_team', 'bowling_team']
    df = df.dropna(subset=['runs_off_bat'])
    X = pd.get_dummies(df[features])
    y = df['runs_off_bat']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model, X_test, y_test 