import streamlit as st
import pandas as pd
import plotly.express as px
from data_processing import load_data, get_player_stats
from model import train_runs_model

st.set_page_config(page_title="Australian Men's Cricket Team Dashboard", layout="wide")

# Load data
DATA_PATH = 'Data/AUS_ODI_Match_Data_2018_2023.csv'
df = load_data(DATA_PATH)

# Train model for AI prediction
model, X_test, y_test = train_runs_model(df)

# Tabs for main dashboard and advanced analytics
main_tab, advanced_tab = st.tabs(["Dashboard", "Advanced Analytics"])

with main_tab:
    # Sidebar filters (dynamic options)
    seasons = ['All'] + sorted(df['season'].dropna().unique().tolist())
    season = st.sidebar.selectbox('Season', seasons)

    dff_season = df if season == 'All' else df[df['season'] == season]
    venues = ['All'] + sorted(dff_season['venue'].dropna().unique().tolist())
    venue = st.sidebar.selectbox('Venue', venues)

    dff_venue = dff_season if venue == 'All' else dff_season[dff_season['venue'] == venue]
    opponents = ['All'] + sorted(dff_venue['bowling_team'].dropna().unique().tolist())
    opponent = st.sidebar.selectbox('Opponent', opponents)

    dff = dff_venue if opponent == 'All' else dff_venue[dff_venue['bowling_team'] == opponent]

    # Only Australian players for all dropdowns
    au_strikers = set(df[df['batting_team'] == 'Australia']['striker'].dropna().unique())
    au_bowlers = set(df[df['bowling_team'] == 'Australia']['bowler'].dropna().unique())
    aus_players = sorted(au_strikers.union(au_bowlers))
    # Separate lists for batsmen and bowlers
    aus_batsmen = sorted(au_strikers)
    aus_bowlers_list = sorted(au_bowlers)

    # Player selection
    players = [p for p in aus_players if p in dff['striker'].unique()]
    if len(players) < 2:
        st.warning('Not enough Australian players in filtered data. Please broaden your filters.')
        st.stop()

    player1 = st.selectbox('Select Player 1', players, index=0)
    player2 = st.selectbox('Select Player 2', players, index=1)

    # Team summary
    team_runs = dff[dff['batting_team'] == 'Australia']['runs_off_bat'].sum()
    team_wickets = dff[dff['bowling_team'] == 'Australia']['player_dismissed'].count()
    team_summary = f"Team Runs: {team_runs} | Team Wickets Taken: {team_wickets} | Matches: {dff['match_id'].nunique()}"
    st.markdown(f"### Team Summary\n{team_summary}")

    def player_section(player, dff, model=None):
        stats = get_player_stats(dff, player)
        player_df = dff[dff['striker'] == player]
        st.markdown(f"#### {player} Stats")
        st.write(f"Total Runs: {stats['runs']} | Total Wickets: {stats['wickets']}")
        if not player_df.empty:
            trend = player_df.groupby('start_date')['runs_off_bat'].sum().rolling(5).mean().reset_index()
            fig = px.line(trend, x='start_date', y='runs_off_bat', title=f'Runs (5-match MA): {player}')
            st.plotly_chart(fig, use_container_width=True)
            # AI Prediction
            if model is not None:
                features = player_df.iloc[-1][['season', 'venue', 'batting_team', 'bowling_team']]
                X_pred = pd.get_dummies(pd.DataFrame([features]))
                for col in model.feature_names_in_:
                    if col not in X_pred.columns:
                        X_pred[col] = 0
                X_pred = X_pred[model.feature_names_in_]
                pred_runs = model.predict(X_pred)[0]
                st.info(f"Predicted Runs (next match): {pred_runs:.2f}")
            # Download
            csv = player_df.to_csv(index=False).encode('utf-8')
            st.download_button(f"Download {player} Stats as CSV", data=csv, file_name=f"{player}_stats.csv", mime='text/csv')
        else:
            st.write("No data available.")

    col1, col2 = st.columns(2)
    with col1:
        player_section(player1, dff, model)
    with col2:
        player_section(player2, dff)

    # Player comparison
    comp_df = pd.DataFrame({
        'Player': [player1, player2],
        'Runs': [get_player_stats(dff, player1)['runs'], get_player_stats(dff, player2)['runs']],
        'Wickets': [get_player_stats(dff, player1)['wickets'], get_player_stats(dff, player2)['wickets']]
    })
    comp_fig = px.bar(comp_df, x='Player', y=['Runs', 'Wickets'], barmode='group', title='Player Comparison')
    st.plotly_chart(comp_fig, use_container_width=True)

with advanced_tab:
    adv_tabs = st.tabs([
        "Player Stats",
        "Partnership Analysis",
        "Head-to-Head Stats",
        "Interactive Charts"
    ])

    # --- Player Stats tab (updated) ---
    with adv_tabs[0]:
        st.header("Advanced Player Analytics")
        adv_players = [p for p in aus_players if p in df['striker'].unique()]
        adv_player = st.selectbox('Select Player for Advanced Stats', adv_players)
        adv_opponents = sorted(df['bowling_team'].dropna().unique().tolist())
        adv_opponent = st.selectbox('Select Opponent Team', adv_opponents, key='adv_opponent')
        # Filter data for player vs opponent
        adv_df = df[(df['striker'] == adv_player) & (df['bowling_team'] == adv_opponent)]
        bowler_df = df[(df['bowler'] == adv_player) & (df['batting_team'] == adv_opponent)]
        # Batting stats vs opponent
        total_runs = adv_df['runs_off_bat'].sum()
        total_balls = adv_df.shape[0]
        outs = adv_df['player_dismissed'].eq(adv_player).sum()
        batting_avg = total_runs / outs if outs > 0 else float('nan')
        strike_rate = (total_runs / total_balls) * 100 if total_balls > 0 else float('nan')
        # Bowling stats vs opponent
        total_balls_bowled = bowler_df.shape[0]
        total_runs_conceded = bowler_df['runs_off_bat'].sum() + bowler_df['extras'].sum()
        wickets_taken = bowler_df['player_dismissed'].notna().sum()
        bowling_avg = total_runs_conceded / wickets_taken if wickets_taken > 0 else float('nan')
        economy = (total_runs_conceded / total_balls_bowled) * 6 if total_balls_bowled > 0 else float('nan')
        st.subheader(f"{adv_player} vs {adv_opponent} - Batting Stats")
        st.write(f"Batting Average: {batting_avg:.2f}" if outs > 0 else "Batting Average: N/A")
        st.write(f"Strike Rate: {strike_rate:.2f}" if total_balls > 0 else "Strike Rate: N/A")
        st.subheader(f"{adv_player} vs {adv_opponent} - Bowling Stats")
        st.write(f"Bowling Average: {bowling_avg:.2f}" if wickets_taken > 0 else "Bowling Average: N/A")
        st.write(f"Economy Rate: {economy:.2f}" if total_balls_bowled > 0 else "Economy Rate: N/A")
        # Visualizations
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Runs per Match")
            if not adv_df.empty:
                runs_per_match = adv_df.groupby(['match_id', 'start_date'])['runs_off_bat'].sum().reset_index()
                fig_runs = px.line(runs_per_match, x='start_date', y='runs_off_bat', title=f'Runs per Match vs {adv_opponent}')
                st.plotly_chart(fig_runs, use_container_width=True)
            else:
                st.write("No batting data available.")
        with col2:
            st.subheader("Dismissal Types")
            if not adv_df.empty:
                dismissal_counts = adv_df['wicket_type'].value_counts().reset_index()
                dismissal_counts.columns = ['Dismissal Type', 'Count']
                if not dismissal_counts.empty:
                    fig_dismissal = px.pie(dismissal_counts, names='Dismissal Type', values='Count', title=f'Dismissal Types vs {adv_opponent}')
                    st.plotly_chart(fig_dismissal, use_container_width=True)
                else:
                    st.write("No dismissal data available.")
            else:
                st.write("No batting data available.")
        # Runs by venue
        st.subheader("Runs by Venue")
        if not adv_df.empty:
            venue_runs = adv_df.groupby('venue')['runs_off_bat'].sum().reset_index()
            fig_venue = px.bar(venue_runs, x='venue', y='runs_off_bat', title=f'Runs by Venue vs {adv_opponent}')
            st.plotly_chart(fig_venue, use_container_width=True)
        else:
            st.write("No batting data available.")

    # --- Partnership Analysis tab ---
    with adv_tabs[1]:
        st.header("Partnership Analysis")
        partner_players = [p for p in aus_players if p in df['striker'].unique()]
        selected_player = st.selectbox('Select Player for Partnership Analysis', partner_players, key='partnership_player')
        partnership_df = df[(df['striker'] == selected_player) | (df['non_striker'] == selected_player)].copy()
        partnership_df['partner'] = partnership_df.apply(
            lambda row: row['non_striker'] if row['striker'] == selected_player else row['striker'],
            axis=1
        )
        partner_stats = (
            partnership_df
            .groupby('partner')['runs_off_bat']
            .sum()
            .reset_index()
            .sort_values('runs_off_bat', ascending=False)
            .head(10)
        )
        st.subheader(f"Top 10 Batting Partnerships for {selected_player}")
        st.bar_chart(partner_stats.set_index('partner'))
        st.dataframe(partner_stats.rename(columns={'partner': 'Partner', 'runs_off_bat': 'Total Runs'}))

    # --- Head-to-Head Stats tab ---
    with adv_tabs[2]:
        st.header("Head-to-Head Stats")

        # Player type selection
        col1, col2 = st.columns(2)
        with col1:
            h2h_player_type = st.selectbox('Select Player Type', ['Batsman', 'Bowler'], key='h2h_player_type')
        
        # Player selection based on type
        with col2:
            if h2h_player_type == 'Batsman':
                h2h_players = [p for p in aus_batsmen if p in df['striker'].unique()]
                h2h_player = st.selectbox('Select Batsman', h2h_players, key='h2h_player')
                # Only show teams this batsman has faced
                h2h_teams = sorted(df[df['striker'] == h2h_player]['bowling_team'].dropna().unique())
            else:  # Bowler
                h2h_players = [p for p in aus_bowlers_list if p in df['bowler'].unique()]
                h2h_player = st.selectbox('Select Bowler', h2h_players, key='h2h_player')
                # Only show teams this bowler has bowled against
                h2h_teams = sorted(df[df['bowler'] == h2h_player]['batting_team'].dropna().unique())
        
        if not h2h_teams:
            st.warning(f"No opponents found for this {h2h_player_type.lower()}.")
            st.stop()
        
        h2h_team = st.selectbox('Select Opponent Team', h2h_teams, key='h2h_team')

        # Filter for this matchup based on player type
        if h2h_player_type == 'Batsman':
            h2h_df = df[(df['striker'] == h2h_player) & (df['bowling_team'] == h2h_team)]
            
            # Compute batting stats
            total_runs   = h2h_df['runs_off_bat'].sum()
            total_balls  = len(h2h_df)
            dismissals   = h2h_df['player_dismissed'].eq(h2h_player).sum()
            batting_avg  = total_runs / dismissals if dismissals > 0 else float('nan')
            strike_rate  = (total_runs / total_balls) * 100 if total_balls > 0 else float('nan')

            # Display batting metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Total Runs", int(total_runs))
            with col2:
                st.metric("Batting Average", f"{batting_avg:.2f}" if dismissals > 0 else "N/A")
            with col3:
                st.metric("Strike Rate", f"{strike_rate:.2f}" if total_balls > 0 else "N/A")

            # Bar chart: Batting Average vs Strike Rate
            stats_df = pd.DataFrame({
                'Metric': ['Batting Average', 'Strike Rate'],
                'Value': [batting_avg, strike_rate]
            })
            fig_stats = px.bar(
                stats_df,
                x='Metric',
                y='Value',
                title=f"{h2h_player} — Batting Avg & SR vs {h2h_team}",
                text_auto='.2f'
            )
            st.plotly_chart(fig_stats, use_container_width=True)
            
        else:  # Bowler
            h2h_df = df[(df['bowler'] == h2h_player) & (df['batting_team'] == h2h_team)]
            
            # Compute bowling stats
            total_balls_bowled = len(h2h_df)
            total_runs_conceded = h2h_df['runs_off_bat'].sum() + h2h_df['extras'].sum()
            wickets_taken = h2h_df['player_dismissed'].notna().sum()
            bowling_avg = total_runs_conceded / wickets_taken if wickets_taken > 0 else float('nan')
            economy = (total_runs_conceded / total_balls_bowled) * 6 if total_balls_bowled > 0 else float('nan')

            # Display bowling metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Wickets Taken", int(wickets_taken))
            with col2:
                st.metric("Bowling Average", f"{bowling_avg:.2f}" if wickets_taken > 0 else "N/A")
            with col3:
                st.metric("Economy Rate", f"{economy:.2f}" if total_balls_bowled > 0 else "N/A")

            # Bar chart: Bowling Average vs Economy Rate
            stats_df = pd.DataFrame({
                'Metric': ['Bowling Average', 'Economy Rate'],
                'Value': [bowling_avg, economy]
            })
            fig_stats = px.bar(
                stats_df,
                x='Metric',
                y='Value',
                title=f"{h2h_player} — Bowling Avg & Economy vs {h2h_team}",
                text_auto='.2f'
            )
            st.plotly_chart(fig_stats, use_container_width=True)

        # Top 10 Scores/Wickets calculation based on player type
        if h2h_player_type == 'Batsman':
            # Top 10 batting scores
            top_scores = (
                h2h_df
                .groupby(['match_id', 'start_date'])['runs_off_bat']
                .sum()
                .reset_index()
                .sort_values('runs_off_bat', ascending=False)
                .head(10)
            )

            # Display the table
            st.subheader(f"Top 10 Scores for {h2h_player} vs {h2h_team}")
            st.dataframe(
                top_scores.rename(columns={
                    'start_date': 'Date',
                    'runs_off_bat': 'Runs',
                    'match_id': 'Match ID'
                })
            )

            if not top_scores.empty:
                fig_top = px.bar(
                    top_scores,
                    x='start_date',
                    y='runs_off_bat',
                    hover_data=['match_id'],
                    labels={'start_date': 'Date', 'runs_off_bat': 'Runs', 'match_id': 'Match ID'},
                    title=f"Top 10 Innings of {h2h_player} vs {h2h_team}",
                    text_auto=True
                )
                st.plotly_chart(fig_top, use_container_width=True)
                
        else:  # Bowler
            # Top 10 bowling performances (wickets taken)
            top_performances = (
                h2h_df
                .groupby(['match_id', 'start_date'])
                .agg({
                    'player_dismissed': 'count',
                    'runs_off_bat': 'sum',
                    'extras': 'sum'
                })
                .reset_index()
                .rename(columns={'player_dismissed': 'wickets'})
                .sort_values('wickets', ascending=False)
                .head(10)
            )

            # Display the table
            st.subheader(f"Top 10 Bowling Performances for {h2h_player} vs {h2h_team}")
            st.dataframe(
                top_performances.rename(columns={
                    'start_date': 'Date',
                    'wickets': 'Wickets',
                    'runs_off_bat': 'Runs Conceded',
                    'extras': 'Extras',
                    'match_id': 'Match ID'
                })
            )

            if not top_performances.empty:
                fig_top = px.bar(
                    top_performances,
                    x='start_date',
                    y='wickets',
                    hover_data=['match_id', 'runs_off_bat', 'extras'],
                    labels={'start_date': 'Date', 'wickets': 'Wickets', 'match_id': 'Match ID'},
                    title=f"Top 10 Bowling Performances of {h2h_player} vs {h2h_team}",
                    text_auto=True
                )
                st.plotly_chart(fig_top, use_container_width=True)

    # --- Interactive Charts tab ---
    with adv_tabs[3]:
        st.header("Interactive Charts")
        col1, col2, col3 = st.columns(3)
        with col1:
            player_type = st.selectbox('Select Player Type', ['Batsman', 'Bowler'], key='player_type')
        with col2:
            if player_type == 'Batsman':
                # Only Australian batsmen
                chart_players = aus_batsmen
            else:  # Bowler
                # Only Australian bowlers
                chart_players = aus_bowlers_list
            chart_player = st.selectbox('Select Player', chart_players, key='chart_player')
        with col3:
            # Filter opponents based on player type and selected player
            if player_type == 'Batsman':
                # Only teams this batsman has faced
                chart_opponents = sorted(df[df['striker'] == chart_player]['bowling_team'].dropna().unique())
            else:  # Bowler
                # Only teams this bowler has bowled against
                chart_opponents = sorted(df[df['bowler'] == chart_player]['batting_team'].dropna().unique())
            if not chart_opponents:
                st.warning(f"No opponents found for {chart_player} as {player_type.lower()}.")
                st.stop()
            chart_opponent = st.selectbox('Select Opponent Team', chart_opponents, key='chart_opponent')
        if player_type == 'Batsman':
            player_df = df[(df['striker'] == chart_player) & (df['bowling_team'] == chart_opponent)]
            st.subheader(f"{chart_player} (Batsman) vs {chart_opponent}")
            # Dismissal types pie chart
            st.subheader("Dismissal Types")
            dismissal_counts = player_df['wicket_type'].value_counts().reset_index()
            dismissal_counts.columns = ['Dismissal Type', 'Count']
            if not dismissal_counts.empty:
                fig_pie = px.pie(dismissal_counts, names='Dismissal Type', values='Count', title=f'Dismissal Types for {chart_player}')
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.write("No dismissal data available.")
            # Runs scored
            total_runs = player_df['runs_off_bat'].sum()
            st.metric("Total Runs Scored", int(total_runs))
        else:  # Bowler
            bowler_df = df[(df['bowler'] == chart_player) & (df['batting_team'] == chart_opponent)]
            st.subheader(f"{chart_player} (Bowler) vs {chart_opponent}")
            # Dismissal types pie chart
            st.subheader("Dismissal Types")
            dismissal_counts = bowler_df['wicket_type'].value_counts().reset_index()
            dismissal_counts.columns = ['Dismissal Type', 'Count']
            if not dismissal_counts.empty:
                fig_pie = px.pie(dismissal_counts, names='Dismissal Type', values='Count', title=f'Dismissal Types for {chart_player}')
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.write("No dismissal data available.")
            # Runs conceded
            total_runs_conceded = bowler_df['runs_off_bat'].sum() + bowler_df['extras'].sum()
            st.metric("Total Runs Conceded", int(total_runs_conceded))
