import streamlit as st
import pandas as pd
import numpy as np
import requests
import matplotlib.pyplot as plt
import seaborn as sns

# --- PAGE CONFIGURATION ---
st.set_page_config(
    page_title="FPL Moneyball Scout",
    page_icon="⚽",
    layout="wide"
)

# --- HEADER ---
st.title("⚽ The FPL Moneyball Scout (2025 Edition)")
st.markdown("""
This app uses a **custom 'Smart Algorithm'** to identify undervalued players in Fantasy Premier League.
It combines **Expected Data (xGI)**, **Defensive Workrate**, and **Set Piece Potential** to rank players.
""")

# --- SIDEBAR FILTERS ---
st.sidebar.header("⚙️ Scouting Filters")
budget = st.sidebar.slider("💰 Max Budget (£m)", 4.0, 15.0, 15.0, 0.1)
min_minutes = st.sidebar.slider("⏱️ Min Minutes Played", 0, 1500, 500, 50)

st.sidebar.markdown("---")
st.sidebar.subheader("🧠 Algorithm Weights")
st.sidebar.markdown("Adjust how the AI values different attributes:")

# Interactive Weights
w_form = st.sidebar.slider("Importance of Form/Fixture", 0.1, 1.0, 0.4)
w_attack = st.sidebar.slider("Importance of Attacking Stats", 0.1, 1.0, 0.4)
w_defense = st.sidebar.slider("Importance of Clean Sheets", 0.1, 1.0, 0.2)

# --- FUNCTION: DATA LOADING (Cached) ---
@st.cache_data
def load_data():
    url = 'https://fantasy.premierleague.com/api/bootstrap-static/'
    r = requests.get(url)
    data = r.json()
    df = pd.DataFrame(data['elements'])
    teams = pd.DataFrame(data['teams'])
    
    # Map Teams
    team_map = {t['id']: t['name'] for t in data['teams']}
    df['team'] = df['team'].map(team_map)

    # Map Positions
    df['position'] = df['element_type'].map({1: 'GKP', 2: 'DEF', 3: 'MID', 4: 'FWD'})

    # Clean Costs
    df['now_cost'] = df['now_cost'] / 10

    # Fix Set Piece Data (NaN -> 99)
    df['penalties_order'] = df['penalties_order'].fillna(99).astype(int)
    df['corners_and_indirect_freekicks_order'] = df['corners_and_indirect_freekicks_order'].fillna(99).astype(int)

    # Convert Stats to Numeric
    cols = ['form', 'ep_next', 'expected_goals', 'expected_assists', 'clean_sheets', 'bps', 'influence', 'minutes']
    for col in cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    return df

# Load the data
raw_df = load_data()

# --- PRE-PROCESSING & METRICS ---
df = raw_df.copy()

# Filter by user selection
df = df[df['minutes'] >= min_minutes]
df = df[df['now_cost'] <= budget]

# Calculate Base Metrics (Per 90)
df['xGI'] = df['expected_goals'] + df['expected_assists']
df['xGI_per_90'] = (df['xGI'] / df['minutes']) * 90
df['defense_work_per_90'] = ((df['bps'] + df['influence']) / df['minutes']) * 90
df['clean_sheet_potential'] = (df['clean_sheets'] / df['minutes']) * 90

# Calculate Set Piece Score
def calculate_set_piece_score(row):
    score = 0
    if row['penalties_order'] == 1: score += 50
    if row['corners_and_indirect_freekicks_order'] == 1: score += 20
    return score

df['set_piece_score'] = df.apply(calculate_set_piece_score, axis=1)

# --- THE SMART ALGORITHM 🧠 ---
def smart_algorithm(row):
    # -- DEFENDERS & GKP --
    if row['position'] in ['DEF', 'GKP']:
        # 1. Clean Sheet (Weighted by user input w_defense)
        # We combine Past Clean Sheets + Future Difficulty (ep_next)
        cs_score = (row['clean_sheet_potential'] * w_defense) + (row['ep_next'] * w_defense)
        
        # 2. Defensive Contribution (Fixed weight)
        def_work = row['defense_work_per_90'] * 0.3
        
        # 3. Goal/Assist Threat (Weighted by user input w_attack)
        # Defenders get a bonus if they take free kicks
        attack_threat = row['xGI_per_90'] * 100 * (w_attack * 0.5) 
        
        return cs_score + def_work + attack_threat

    # -- ATTACKERS (MID/FWD) --
    else:
        # 1. Performance (Weighted by user input w_attack)
        performance = row['xGI_per_90'] * 100 * w_attack
        
        # 2. Set Pieces (Fixed weight)
        set_pieces = row['set_piece_score'] * 0.2
        
        # 3. Form & Opponent (Weighted by user input w_form)
        context = (row['form'] * 2 + row['ep_next'] * 3) * w_form
        
        return performance + set_pieces + context

df['smart_score'] = df.apply(smart_algorithm, axis=1)

# Sort final list
final_df = df.sort_values('smart_score', ascending=False)

# --- VISUALIZATION SECTION ---

# 1. The Main Scatter Plot
st.subheader("📊 Market Analysis: Price vs. Smart Score")
st.markdown("Players in the **top-left** are the best value for money.")

fig, ax = plt.subplots(figsize=(12, 7))
sns.scatterplot(
    data=final_df.head(50), 
    x='now_cost', 
    y='smart_score', 
    hue='position', 
    palette='viridis', 
    s=150, 
    alpha=0.8,
    edgecolor='black',
    ax=ax
)

# Dynamic Labels (Top 10)
for i in range(10):
    if i < len(final_df):
        player = final_df.iloc[i]
        ax.text(player['now_cost']+0.1, player['smart_score'], player['web_name'], weight='bold')

plt.xlabel("Price (£m)")
plt.ylabel("Smart Score")
plt.grid(True, alpha=0.3)
st.pyplot(fig)

# 2. The Dream Team Tables
st.subheader("🏆 The Dream Team (Top Ranked by Position)")

col1, col2, col3 = st.columns(3)

with col1:
    st.write("🛡️ **Top Defenders**")
    def_df = final_df[final_df['position'] == 'DEF'].head(5)
    st.dataframe(def_df[['web_name', 'team', 'now_cost', 'smart_score']], hide_index=True)

with col2:
    st.write("⚔️ **Top Midfielders**")
    mid_df = final_df[final_df['position'] == 'MID'].head(5)
    st.dataframe(mid_df[['web_name', 'team', 'now_cost', 'smart_score']], hide_index=True)

with col3:
    st.write("🏹 **Top Forwards**")
    fwd_df = final_df[final_df['position'] == 'FWD'].head(5)
    st.dataframe(fwd_df[['web_name', 'team', 'now_cost', 'smart_score']], hide_index=True)

# --- DOWNLOAD DATA ---
st.markdown("---")
st.subheader("📥 Download Your Report")
csv = final_df[['web_name', 'position', 'team', 'now_cost', 'smart_score', 'xGI', 'form', 'ep_next']].to_csv(index=False).encode('utf-8')

st.download_button(
    "Download Data as CSV",
    csv,
    "fpl_smart_report.csv",
    "text/csv",
    key='download-csv'
)