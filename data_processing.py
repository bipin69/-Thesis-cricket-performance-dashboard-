import pandas as pd

def load_data(filepath):
    df = pd.read_csv(filepath)
    df['start_date'] = pd.to_datetime(df['start_date'])
    return df

def get_player_stats(df, player_name):
    runs = df[df['striker'] == player_name]['runs_off_bat'].sum()
    wickets = df[df['player_dismissed'] == player_name].shape[0]
    return {'runs': runs, 'wickets': wickets}

def filter_australia_matches(df):
    return df[(df['batting_team'] == 'Australia') | (df['bowling_team'] == 'Australia')]

def save_australia_data(input_path, output_path):
    df = load_data(input_path)
    aus_df = filter_australia_matches(df)
    aus_df.to_csv(output_path, index=False)

def filter_season_range(df, start_season, end_season):
    df = df.copy()
    df['season_start'] = df['season'].astype(str).str.extract(r'(\d{4})').astype(int)
    return df[df['season_start'].between(start_season, end_season)]

def save_australia_data_season_range(input_path, output_path, start_season, end_season):
    df = load_data(input_path)
    aus_df = filter_australia_matches(df)
    aus_df = filter_season_range(aus_df, start_season, end_season)
    aus_df.to_csv(output_path, index=False) 