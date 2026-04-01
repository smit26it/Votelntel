

import streamlit as st
import pandas as pd
import numpy as np
import io

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder


@st.cache_data
def load_data():
    try:
        df = pd.read_csv("updated_complete_advanced_election_dataset.csv")   # <-- YOUR FILE NAME
        df.fillna(0, inplace=True)
        return df
    except Exception as e:
        st.error(f"🚨 Error loading dataset: {e}")
        return pd.DataFrame()


st.set_page_config(page_title="VoteIntel", layout="wide")


st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    :root{--accent:#2b6cb0; --accent-2:#4c86d7; --muted:#f7f9fc; --card:#ffffff}
    .stApp, .stApp .main {font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, 'Helvetica Neue', Arial; background: linear-gradient(90deg, var(--muted), #ffffff); color:#07203a}
    .stMarkdown h1, .stTitle {color:var(--accent); letter-spacing:-0.5px}
    /* Make dropdown/select labels solid blue */
    .stSelectbox label, .stMultiSelect label, .stNumberInput label, .stTextInput label, .stSlider label, .stRadio label {
        color: #0d47a1 !important;
        font-weight: 700 !important;
    }
    .stButton>button{background: linear-gradient(90deg,var(--accent-2),var(--accent)); color:#fff; border-radius:10px; padding:8px 14px; box-shadow:0 6px 18px rgba(43,108,176,0.12); border:none; transition:transform .12s ease, box-shadow .12s ease}
    .stButton>button:hover{transform:translateY(-3px); box-shadow:0 12px 28px rgba(43,108,176,0.18)}
    .stSelectbox, .stNumberInput, .stTextInput {transition: box-shadow .12s ease}
    .stSelectbox:hover > div, .stNumberInput:hover > div, .stTextInput:hover > div {box-shadow:0 8px 20px rgba(43,108,176,0.06); border-radius:8px}
    table tbody tr:hover {background-color:#eef6ff !important}
    table thead th {background:#f6f9fc; color:#123255}
    .footer {text-align:center; color:#6b7280; margin-top:18px}
    .sample-download .stButton>button {background: #000000; color:#ffffff; border-radius:10px; padding:8px 14px; box-shadow:0 6px 18px rgba(0,0,0,0.12); border:none; transition:transform .12s ease, box-shadow .12s ease}
    .sample-download .stButton>button:hover {transform:translateY(-3px); box-shadow:0 12px 28px rgba(0,0,0,0.18)}
    .bulk-download .stButton>button {background: #ffffff; color:#000000; border: 2px solid #000000; border-radius:10px; padding:8px 14px; box-shadow:0 6px 18px rgba(43,108,176,0.12); transition:transform .12s ease, box-shadow .12s ease}
    .bulk-download .stButton>button:hover {transform:translateY(-3px); box-shadow:0 12px 28px rgba(43,108,176,0.18); background: #f0f8ff;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🗳️ VoteIntel - Election Prediction System")
st.write("Predict whether a candidate will WIN or LOSE")

# Sidebar menu
menu = st.sidebar.radio("Chooe Feature", ["Prediction", "Bulk Scanner", "Sample Data", "Compare Candidates"])

df = load_data()


if df.empty:
    st.stop()

# ================================
# DATA PROCESSING AND MODEL TRAINING
# ================================
df["Total_Votes"] = df.groupby(["State", "Constituency", "Year"])["Votes"].transform("sum")

winner_idx = df.groupby(["State", "Constituency", "Year"])["Votes"].idxmax()

df["Winning_Party"] = None
df.loc[winner_idx, "Winning_Party"] = df.loc[winner_idx, "Party"]

df["Winning_Party"] = df.groupby(["State", "Constituency", "Year"])["Winning_Party"].transform("first")

df["Result"] = df.apply(
    lambda row: 1 if row["Party"] == row["Winning_Party"] else 0,
    axis=1
)
 


categorical_cols = ["State", "Party", "Education_Level", "Profession"]

encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    encoders[col] = le


features = [
    "State",
    "Party",
    "Criminal_Cases",
    "Total_Assets",
    "Liabilities",
    "Literacy_Rate",
    "Population",
    "Urban_Rural_Ratio",
    "SC_ST_Percentage",
    "Gender_Ratio",
    "Tweets_Mentions"
]

X = df[features]
y = df["Result"]

# ================================
# TRAIN MODEL
# ================================
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X, y)


# ================================
# MENU SECTIONS
# ================================

# Shared demographic variables
literacy = 75.0
population = 100000
urban_ratio = 0.5
sc_st = 20.0
gender_ratio = 0.95

if menu == "Prediction":
    st.subheader("🧾 Enter Candidate Details")

    col1, col2 = st.columns(2)

    with col1:
        state = st.selectbox("State", encoders["State"].classes_)
        party = st.selectbox("Party", encoders["Party"].classes_)
        education = st.selectbox("Education Level", encoders["Education_Level"].classes_)
        profession = st.selectbox("Profession", encoders["Profession"].classes_)

        criminal_cases = st.number_input("Criminal Cases", 0, 50, 0)
        assets = st.number_input("Total Assets", 0.0, 1e9, 100000.0)
        liabilities = st.number_input("Liabilities", 0.0, 1e9, 50000.0)

    with col2:
        literacy = st.slider("Literacy Rate", 0.0, 100.0, 75.0)
        population = st.number_input("Population", 1000, 10000000, 100000)
        urban_ratio = st.slider("Urban Ratio", 0.0, 1.0, 0.5)

        sc_st = st.slider("SC/ST Percentage", 0.0, 100.0, 20.0)
        gender_ratio = st.slider("Gender Ratio", 0.0, 1.0, 0.95)
        tweets = st.number_input("Tweet Mentions", 0, 100000, 1000)


    input_data = pd.DataFrame([{
        "State": encoders["State"].transform([state])[0],
        "Party": encoders["Party"].transform([party])[0],
        "Criminal_Cases": criminal_cases,
        "Total_Assets": assets,
        "Liabilities": liabilities,
        "Literacy_Rate": literacy,
        "Population": population,
        "Urban_Rural_Ratio": urban_ratio,
        "SC_ST_Percentage": sc_st,
        "Gender_Ratio": gender_ratio,
        "Tweets_Mentions": tweets
    }])


    if st.button("🔍 Predict Result"):
        prediction = model.predict(input_data)

        if prediction[0] == 1:
            st.success("🎉 Candidate is likely to WIN")
        else:
            st.error("❌ Candidate is likely to LOSE")

        # Detailed probability and feature-based insights
        try:
            proba = model.predict_proba(input_data)[0]
            win_prob = proba[1] if len(proba) > 1 else proba[0]
            st.write(f"Model confidence: {win_prob*100:.1f}%")
        except Exception:
            win_prob = None

       
        try:
            msgs = []
            overall = df["Result"].mean() if "Result" in df.columns else None

            # Assets (positive signal)
            if "Total_Assets" in df.columns:
                median_assets = float(df["Total_Assets"].median())
                if assets >= median_assets * 1.1:
                    msgs.append("High assets — may increase electability")

            # Liabilities (negative signal)
            if "Liabilities" in df.columns:
                median_liab = float(df["Liabilities"].median())
                if liabilities >= median_liab * 1.1:
                    msgs.append("High liabilities — may reduce perceived financial stability")

            # Criminal cases (negative signal)
            if "Criminal_Cases" in df.columns:
                median_cc = float(df["Criminal_Cases"].median())
                if criminal_cases >= median_cc * 1.1:
                    msgs.append("High criminal case count may reduce electability — consider addressing legal/credibility issues")

            # Party support (historical win rate)
            try:
                if "Party" in encoders:
                    party_code = encoders["Party"].transform([party])[0]
                    party_win_rate = df[df["Party"] == party_code]["Result"].mean()
                    if overall is not None and not np.isnan(party_win_rate) and party_win_rate > overall * 1.05:
                        msgs.append("Strong party historical win rate — positive support signal")
            except Exception:
                pass

            # Education effect (negative if below average)
            try:
                if "Education_Level" in encoders:
                    edu_code = encoders["Education_Level"].transform([education])[0]
                    edu_win_rate = df[df["Education_Level"] == edu_code]["Result"].mean()
                    if overall is not None and not np.isnan(edu_win_rate) and edu_win_rate < overall * 0.95:
                        msgs.append("Low education may reduce probability")
            except Exception:
                pass

            # Social/media visibility
            if "Tweets_Mentions" in df.columns:
                median_tweets = float(df["Tweets_Mentions"].median())
                if tweets < median_tweets * 0.8:
                    msgs.append("Low social media mentions may limit visibility — increase outreach")

            # Display messages only if there are relevant signals
            if msgs:
                st.subheader("Insights / Recommendations")
                for m in msgs:
                    st.info(m)
        except Exception as e:
            st.warning(f"Could not compute recommendations: {e}")

elif menu == "Compare Candidates":
    st.subheader("🔁 Compare Candidates")
    st.write("Use the fields below to compare two candidate profiles side by side")
    left, right = st.columns(2)

    with left:
        st.markdown("**Candidate A**")
        a_state = st.selectbox("State (A)", encoders["State"].classes_, key="state_a")
        a_party = st.selectbox("Party (A)", encoders["Party"].classes_, key="party_a")
        a_education = st.selectbox("Education (A)", encoders["Education_Level"].classes_, key="edu_a")
        a_assets = st.number_input("Assets (A)", 0.0, 1e9, 100000.0, key="assets_a")
        a_criminal = st.number_input("Criminal Cases (A)", 0, 50, 0, key="cc_a")
        a_liabilities = st.number_input("Liabilities (A)", 0.0, 1e9, 50000.0, key="liab_a")
        a_tweets = st.number_input("Tweets (A)", 0, 100000, 1000, key="tw_a")

        with right:
            st.markdown("**Candidate B**")
            b_state = st.selectbox("State (B)", encoders["State"].classes_, key="state_b")
            b_party = st.selectbox("Party (B)", encoders["Party"].classes_, key="party_b")
            b_education = st.selectbox("Education (B)", encoders["Education_Level"].classes_, key="edu_b")
            b_assets = st.number_input("Assets (B)", 0.0, 1e9, 80000.0, key="assets_b")
            b_criminal = st.number_input("Criminal Cases (B)", 0, 50, 0, key="cc_b")
            b_liabilities = st.number_input("Liabilities (B)", 0.0, 1e9, 20000.0, key="liab_b")
            b_tweets = st.number_input("Tweets (B)", 0, 100000, 500, key="tw_b")

        if st.button("Compare Now"):
            comp_df = pd.DataFrame([
                {
                    "State": encoders["State"].transform([a_state])[0],
                    "Party": encoders["Party"].transform([a_party])[0],
                    "Criminal_Cases": a_criminal,
                    "Total_Assets": a_assets,
                    "Liabilities": a_liabilities,
                    "Literacy_Rate": df["Literacy_Rate"].median(),
                    "Population": df["Population"].median(),
                    "Urban_Rural_Ratio": df["Urban_Rural_Ratio"].median(),
                    "SC_ST_Percentage": df["SC_ST_Percentage"].median(),
                    "Gender_Ratio": df["Gender_Ratio"].median(),
                    "Tweets_Mentions": a_tweets,
                },
                {
                    "State": encoders["State"].transform([b_state])[0],
                    "Party": encoders["Party"].transform([b_party])[0],
                    "Criminal_Cases": b_criminal,
                    "Total_Assets": b_assets,
                    "Liabilities": b_liabilities,
                    "Literacy_Rate": df["Literacy_Rate"].median(),
                    "Population": df["Population"].median(),
                    "Urban_Rural_Ratio": df["Urban_Rural_Ratio"].median(),
                    "SC_ST_Percentage": df["SC_ST_Percentage"].median(),
                    "Gender_Ratio": df["Gender_Ratio"].median(),
                    "Tweets_Mentions": b_tweets,
                }
            ])

            probs = model.predict_proba(comp_df[features])
            win_probs = [p[1] if len(p) > 1 else p[0] for p in probs]

            # Display side-by-side summary
            a_col, b_col = st.columns(2)
            with a_col:
                st.metric(label="Candidate A — Win Probability", value=f"{win_probs[0]*100:.1f}%")
                st.write("Assets:", f"₹{a_assets:,.0f}")
                st.write("Education:", a_education)

            with b_col:
                st.metric(label="Candidate B — Win Probability", value=f"{win_probs[1]*100:.1f}%")
                st.write("Assets:", f"₹{b_assets:,.0f}")
                st.write("Education:", b_education)

            # Quick comparative note
            if win_probs[0] > win_probs[1]:
                st.success("Candidate A has higher predicted win probability")
            elif win_probs[1] > win_probs[0]:
                st.success("Candidate B has higher predicted win probability")
            else:
                st.info("Both candidates have similar predicted probabilities")

elif menu == "Sample Data":
    st.subheader("📥 Sample Data")
    sample_df = df.head(5)
    st.dataframe(sample_df)

    st.markdown('<div class="sample-download">', unsafe_allow_html=True)
    st.download_button("Download Sample as CSV", sample_df.to_csv(index=False), "sample_data.csv", "text/csv")
    st.download_button("Download Sample as JSON", sample_df.to_json(orient='records', indent=2), "sample_data.json", "application/json")

    def to_sql_inserts(df_to_sql, table_name='sample_data'):
        inserts = []
        for _, row in df_to_sql.iterrows():
            cols = ', '.join(f'`{col}`' for col in df_to_sql.columns)
            vals = ', '.join(f"'{str(val).replace(chr(39), chr(39)*2)}'" for val in row)
            inserts.append(f"INSERT INTO {table_name} ({cols}) VALUES ({vals});")
        return '\n'.join(inserts)

    st.download_button("Download Sample as SQL", to_sql_inserts(sample_df), "sample_data.sql", "text/plain")
    buffer = io.BytesIO()
    sample_df.to_excel(buffer, index=False, engine='openpyxl')
    buffer.seek(0)
    st.download_button("Download Sample as Excel", buffer, "sample_data.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
    st.markdown('</div>', unsafe_allow_html=True)

elif menu == "Bulk Scanner":

    st.subheader("🔍 Bulk Scanner")
    st.write("Upload your data file in CSV, Excel, JSON, or SQL format (same columns as training set)")
    uploaded_file = st.file_uploader("Upload file (CSV, Excel, JSON, SQL)", type=["csv", "xlsx", "xls", "json", "sql"])
    if uploaded_file is not None:
        try:
            file_extension = uploaded_file.name.split('.')[-1].lower()
            if file_extension == 'csv':
                upload_df = pd.read_csv(uploaded_file)
            elif file_extension in ['xlsx', 'xls']:
                upload_df = pd.read_excel(uploaded_file)
            elif file_extension == 'json':
                upload_df = pd.read_json(uploaded_file, orient='records')
            elif file_extension == 'sql':
                # For SQL files, assume it's a file with INSERT statements or a simple format
                # This is a basic implementation; for complex SQL, more parsing is needed
                content = uploaded_file.read().decode('utf-8')
                # Simple parsing for INSERT INTO table VALUES (...) format
                # This is very basic and may not work for all cases
                lines = content.split('\n')
                data = []
                for line in lines:
                    if 'INSERT INTO' in line.upper() and 'VALUES' in line.upper():
                        # Extract values from INSERT statement
                        # This is simplistic; real parsing would use sqlparse
                        start = line.upper().find('VALUES') + 6
                        end = line.find(';', start) if ';' in line[start:] else len(line)
                        values_str = line[start:end].strip()
                        if values_str.startswith('(') and values_str.endswith(')'):
                            values = values_str[1:-1].split(',')
                            # Remove quotes and clean
                            cleaned_values = [v.strip().strip("'\"") for v in values]
                            data.append(cleaned_values)
                if data:
                    # Assume first row is headers or infer
                    # For simplicity, assume no headers in SQL file
                    upload_df = pd.DataFrame(data)
                    # You may need to set column names manually
                    upload_df.columns = features  # Assuming order matches features
                else:
                    st.error("Could not parse SQL file. Please ensure it's in INSERT VALUES format.")
                    st.stop()
            else:
                st.error("Unsupported file format.")
                st.stop()
            
            upload_df.fillna(0, inplace=True)

            for col in categorical_cols:
                if col in upload_df.columns:
                    try:
                        upload_df[col] = encoders[col].transform(upload_df[col])
                    except ValueError as e:
                        if 'unseen labels' in str(e):
                            # Add unknown categories to the encoder
                            unseen_labels = set(upload_df[col]) - set(encoders[col].classes_)
                            encoders[col].classes_ = np.append(encoders[col].classes_, list(unseen_labels))
                            upload_df[col] = encoders[col].transform(upload_df[col])
                        else:
                            raise
                else:
                    st.error(f"Missing column: {col}")
                    st.stop()

            if set(features).issubset(upload_df.columns):
                X_upload = upload_df[features]
                predictions = model.predict(X_upload)
                upload_df["Prediction"] = ["WIN" if p == 1 else "LOSE" for p in predictions]

                st.success(f"Predictions added for {len(upload_df)} rows.")
                st.dataframe(upload_df.head(10))

                result_df = upload_df.head(1000)
                st.markdown('<div class="bulk-download">', unsafe_allow_html=True)
                st.download_button("Download Results as CSV", result_df.to_csv(index=False), "bulk_predictions.csv", "text/csv")
                st.download_button("Download Results as JSON", result_df.to_json(orient='records', indent=2), "bulk_predictions.json", "application/json")

                def to_sql_inserts(dframe, table_name='bulk_predictions'):
                    inserts = []
                    for _, row in dframe.iterrows():
                        cols = ', '.join(f'`{col}`' for col in dframe.columns)
                        vals = ', '.join(f"'{str(val).replace(chr(39), chr(39)*2)}'" for val in row)
                        inserts.append(f"INSERT INTO {table_name} ({cols}) VALUES ({vals});")
                    return '\n'.join(inserts)

                st.download_button("Download Results as SQL", to_sql_inserts(result_df), "bulk_predictions.sql", "text/plain")
                buffer = io.BytesIO()
                result_df.to_excel(buffer, index=False, engine='openpyxl')
                buffer.seek(0)
                st.download_button("Download Results as Excel", buffer, "bulk_predictions.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.error("Uploaded file missing required feature columns.")
        except Exception as e:
            st.error(f"Error processing file: {e}")

st.markdown("---")
st.caption("VoteIntel Project | Machine Learning आधारित Election Prediction System")
 