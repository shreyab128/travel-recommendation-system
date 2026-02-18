import streamlit as st
import pandas as pd
import joblib

import requests

PEXELS_KEY = "m6gMOXsLlN5c3eGSMM0MK61WK9STPLtLg3MTmhfnfcIvb7MjTH9KpR6j"

def get_city_image(city):
    url = "https://api.pexels.com/v1/search"

    headers = {"Authorization": PEXELS_KEY}

    params = {
        "query": city + " city",
        "per_page": 1
    }

    try:
        response = requests.get(url, headers=headers, params=params).json()
        if response["photos"]:
            return response["photos"][0]["src"]["large"]
        else:
            return None
    except:
        return None

def get_city_coordinates(city):
    try:
        url = f"https://nominatim.openstreetmap.org/search?q={city}&format=json"
        response = requests.get(url, headers={"User-Agent": "travel-app"})
        data = response.json()

        if len(data) > 0:
            return float(data[0]["lat"]), float(data[0]["lon"])
    except:
        return None, None

    return None, None

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1200px;
}
</style>
""", unsafe_allow_html=True)

# -------- SESSION --------
if "page" not in st.session_state:
    st.session_state.page="welcome"
if "results" not in st.session_state:
    st.session_state.results=None
if "selected_city" not in st.session_state:
    st.session_state.selected_city=None

# -------- LOAD --------
df_exploded=joblib.load("df_exploded.pkl")
knn_model=joblib.load("knn_model.pkl")
scaler=joblib.load("scaler.pkl")
label_encoders=joblib.load("label_encoders.pkl")

numeric_features=['culture','adventure','nature','beaches','nightlife','cuisine','wellness','urban','seclusion']
feature_means=df_exploded[numeric_features].mean()

# -------- ALLOWED RATINGS --------
allowed_ratings={
'culture':[2,3,4,5],
'adventure':[2,3,4,5],
'nature':[2,3,4,5],
'beaches':[1,2,3,4,5],
'nightlife':[1,2,3,4,5],
'cuisine':[2,3,4,5],
'wellness':[2,3,4,5],
'urban':[1,2,3,4,5],
'seclusion':[1,2,3,4,5]
}

rating_words={1:"Very Low",2:"Low",3:"Average",4:"Good",5:"Excellent"}
reverse_words={v:k for k,v in rating_words.items()}

# ======================================================
# ================= WELCOME ============================
# ======================================================
if st.session_state.page=="welcome":

    st.markdown("""
    <style>
    .stApp {background-image:url("https://images.unsplash.com/photo-1501785888041-af3ef285b470");background-size:cover;}
    .title {color:white;font-size:60px;text-shadow:2px 2px 10px black;font-weight: bold;}
    .subtitle {color:white;font-size:22px;text-shadow:2px 2px 10px black;font-weight: bold;margin-bottom:30px;}
    .stButton>button {background-color:#ff6b6b;color:white;border-radius:8px;}
    </style>
    """,unsafe_allow_html=True)

    st.markdown('<div style="margin-top:250px;margin-left:60px">',unsafe_allow_html=True)
    st.markdown('<div class="title">Welcome to Travel Mate!</div>',unsafe_allow_html=True)
    st.markdown('<div class="subtitle">A Holiday Recommendation System</div>',unsafe_allow_html=True)

    if st.button("Get Recommendations"):
        st.session_state.page="main"
        st.rerun()

# ======================================================
# ================= INPUT ==============================
# ======================================================
elif st.session_state.page=="main":

    st.markdown("""
    <style>
    .banner{background-image:url("https://images.unsplash.com/photo-1507525428034-b723cf961d3e");
    padding:80px;border-radius:20px;color:white;margin-bottom:30px;}

    .stButton>button {
        background-color:#3498db;
        color:white;
        border-radius:8px;
        font-weight:bold;
    }
    </style>
    """,unsafe_allow_html=True)

    if st.button("⬅ Back"):
        st.session_state.page="welcome"; st.rerun()

    st.markdown('<div class="banner"><h1>Travel Mate - Your Smart Travel Companion</h1></div>',unsafe_allow_html=True)

    col1,col2,col3,col4=st.columns(4)

    with col1:
        region = st.selectbox("Region", ["All"] + [r.replace("_", " ").title() for r in label_encoders['region'].classes_])

    with col2:
        budget_ui=st.selectbox("Budget",["Low Budget","Mid-range","Luxury"])
        budget="Budget" if budget_ui=="Low Budget" else budget_ui

    with col3:
        dur_ui=st.selectbox("Duration",["3-4 days","Weekend","Short trip","One week","Long trip"])
        dur_map={"3-4 days":"Day trip","Weekend":"Weekend","Short trip":"Short trip","One week":"One week","Long trip":"Long trip"}
        duration=dur_map[dur_ui]

    with col4:
        season=st.selectbox("Season",label_encoders['season'].classes_)

    temp=st.slider("Temperature",0,40,25)

    # -------- PREFERENCES --------
    st.subheader("Preferences")
    user_ratings={}

    for i in range(0,len(numeric_features),3):
        cols=st.columns(3)
        for j in range(3):
            if i+j<len(numeric_features):
                feat=numeric_features[i+j]
                options=["Skip"]+[rating_words[x] for x in allowed_ratings[feat]]
                choice=cols[j].selectbox(feat.capitalize(),options,key=feat)

                if choice=="Skip":
                    user_ratings[feat]=feature_means[feat]
                else:
                    user_ratings[feat]=reverse_words[choice]

    # -------- RECOMMEND --------
    if st.button("✨ Get Recommendations"):

        # ==============================
        # BUILD USER VECTOR
        # ==============================
        user_vector = []

        for feat in numeric_features:
            user_vector.append(user_ratings[feat])

        user_vector.append(temp)

        user_vector.extend([
            label_encoders['budget_level'].transform([budget])[0],
            label_encoders['ideal_durations'].transform([duration])[0],
            label_encoders['season'].transform([season])[0]
        ])

        # SCALE USER INPUT
        user_scaled = scaler.transform([user_vector])

        # RUN KNN ON FULL DATASET
        distances, indices = knn_model.kneighbors(user_scaled)

        results = df_exploded.iloc[indices[0]].copy()

        # ==============================
        # APPLY FILTERS AFTER KNN
        # ==============================
        if region != "All":
            results = results[
                results["region"].str.lower() == region.lower()
            ]

        results = results[
            results["budget_level"].str.lower() == budget.lower()
        ]

        results = results[
            results["ideal_durations"].str.lower() == duration.lower()
        ]

        # REMOVE DUPLICATES
        results = results.drop_duplicates(subset=["city"])

        # HANDLE EMPTY CASE
        if results.empty:
            st.warning("No destinations found for selected filters")
            st.stop()

        # SAVE RESULTS
        st.session_state.results = results
        st.session_state.selected_city = None
        st.session_state.page = "output"
        st.rerun()

# ======================================================
# ================= OUTPUT =============================
# ======================================================
else:

    st.markdown("""
    <style>
    .stApp {background-color:#1a1a1a;}

    div.stButton > button {
        background-color:#FFD54F;
        color:black;
        font-weight:700;
        border-radius:10px;
        border:none;
        padding:10px;
        font-size:16px;
    }

    div.stButton > button:hover {
        background-color:#FFC107;
    }

    .title-label {
        color:white;
        font-size:28px;
        font-weight:700;
        font-family:'Segoe UI';
        margin-bottom:0px;
    }

    .value-text {
        color:#FFD54F;
        font-size:20px;
        font-family:'Segoe UI';
        margin-top:0px;
    }
    </style>
    """, unsafe_allow_html=True)

    if st.button("⬅ Back"):
        st.session_state.page = "main"
        st.rerun()

    results = st.session_state.results

    if results is None or results.empty:
        st.warning("No recommendations found")
        st.stop()

    left, right = st.columns([1,3])

    # ================= LEFT PANEL =================
    with left:
        st.write("### 🏙 CITIES")

        cities = results["city"].unique()

        for city in cities:
            if st.button(city.upper()):
                st.session_state.selected_city = city

    # ================= RIGHT PANEL =================
    with right:

        if st.session_state.selected_city:

            city_df = results[results["city"] == st.session_state.selected_city]

            if city_df.empty:
                st.warning("Please select a city again.")
                st.stop()

            row = city_df.iloc[0]

            # ======================================
            # CITY IMAGE AT TOP (LEFT ALIGNED)
            # ======================================
            img_url = get_city_image(row["city"])
            if img_url:
                st.image(img_url, width=350)
            else:
                st.info("Image not available for this city")

            # ======================================
            # CITY TITLE
            # ======================================
            st.title(f"{row['city'].upper()}, {row['country'].upper()}")

            region_display = row['region'].replace("_"," ").title()
            budget_display = "Low Budget" if row['budget_level']=="Budget" else row['budget_level']

            # ======================================
            # DETAILS
            # ======================================
            st.markdown(
                f'<p class="title-label">🌍 REGION</p>'
                f'<p class="value-text">{region_display}</p>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<p class="title-label">💰 BUDGET</p>'
                f'<p class="value-text">{budget_display}</p>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<p class="title-label">🗓 IDEAL DURATION</p>'
                f'<p class="value-text">{row["ideal_durations"]}</p>',
                unsafe_allow_html=True
            )

            st.markdown(
                f'<p class="title-label">📝 DESCRIPTION</p>'
                f'<p class="value-text">{row["short_description"]}</p>',
                unsafe_allow_html=True
            )

            # ======================================
            # MAP USING FREE API (NO KEY NEEDED)
            # ======================================
            st.markdown('<p class="title-label">📍 LOCATION MAP</p>', unsafe_allow_html=True)

            lat, lon = get_city_coordinates(row["city"])

            if lat and lon:
                map_df = pd.DataFrame({"lat":[lat],"lon":[lon]})
                st.map(map_df, zoom=5)
            else:
                st.warning("Map location not found")

            # ======================================
            # PREFERENCES
            # ======================================
            st.markdown('<p class="title-label">⭐ PREFERENCES</p>', unsafe_allow_html=True)

            cols = st.columns(3)
            i = 0

            for feat in numeric_features:
                val = int(row[feat])

                cols[i%3].markdown(
                    f'<p class="title-label">{feat.upper()}</p>'
                    f'<p class="value-text">{rating_words[val]}</p>',
                    unsafe_allow_html=True
                )
                i += 1
