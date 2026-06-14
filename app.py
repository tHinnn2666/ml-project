import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

st.set_page_config(
page_title="Fake Review Detection System",
layout="wide"
)

# LOAD FILES

# LOAD FILES

tfidf = joblib.load("tfidf_vectorizer(1).pkl")

recommendation_data = joblib.load("recommendation.pkl")
user_item = recommendation_data["user_item"]
item_similarity = recommendation_data["item_similarity"]

user_stats = joblib.load("user_stats.pkl")

# FIX USER_STATS INDEX

if isinstance(user_stats, pd.DataFrame):

    if "UserId" in user_stats.columns:
        user_stats = user_stats.set_index("UserId")

    user_stats.index = user_stats.index.astype(str)

# FIX USER_ITEM INDEX

user_item.index = user_item.index.astype(str)


# RECOMMEND FUNCTION

def recommend_products(user_id, top_n=5):
    user_ratings = user_item.loc[user_id]
    purchased_mask = user_ratings > 0
    if not purchased_mask.any():
        popular_products = (
            user_item.mean()
            .sort_values(ascending=False)
            .head(top_n)
        )

        return list(
            zip(
                popular_products.index,
                popular_products.values
            )
        )

    predicted_scores = (
        user_ratings.values
        @
        item_similarity.values
    )

    recommendations = pd.Series(
        predicted_scores,
        index=user_item.columns
    )

    recommendations = recommendations[
        ~purchased_mask
    ]

    top_recs = (
        recommendations
        .sort_values(ascending=False)
        .head(top_n)
    )

    return list(
        zip(
            top_recs.index,
            top_recs.values
        )
    )

# UI

st.title(
"Recommendation System"
)

tab1, tab2 = st.tabs(
[
"Trust Score Analysis",
"Recommendation System"
]
)


# TAB 1

with tab1:

    st.header("Trust Score Analysis")

    user_id = st.selectbox(
        "Choose User",
        sorted(user_item.index),
        key="user_select"
    )

    if user_id not in user_stats.index:
        st.error(
            f"User {user_id} not found in user_stats.pkl"
        )
        st.stop()

    row = user_stats.loc[user_id]

    if st.button(
        "Analyze",
        key="analyze_btn"
    ):

        row = user_stats.loc[user_id]

        trust = float(row["trust_score"])

        # ===== KPI =====

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Trust Score",
                round(trust, 3)
            )

        with col2:
            if "behavior_score" in user_stats.columns:
                st.metric(
                    "Behavior Score",
                    round(
                        row["behavior_score"],
                        3
                    )
                )

        with col3:
            if "pred_label" in user_stats.columns:
                st.metric(
                    "Fake Ratio",
                    f"{row['pred_label']*100:.2f}%"
                )

        # ===== Gauge Chart =====

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=trust,
                title={
                    "text":"Trust Score"
                },
                gauge={
                    "axis":{
                        "range":[0,1]
                    }
                }
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        # ===== User Behavior =====

        st.subheader(
            "Behavior Analysis"
        )

        c1, c2 = st.columns(2)

        with c1:

            if "review_count" in user_stats.columns:
                st.metric(
                    "Review Count",
                    int(row["review_count"])
                )

            if "days_active" in user_stats.columns:
                st.metric(
                    "Days Active",
                    int(row["days_active"])
                )

            if "category_diversity" in user_stats.columns:
                st.metric(
                    "Category Diversity",
                    int(row["category_diversity"])
                )

        with c2:

            if "rating_deviation" in user_stats.columns:
                st.metric(
                    "Rating Deviation",
                    round(
                        row["rating_deviation"],
                        2
                    )
                )

            if "review_frequency" in user_stats.columns:
                st.metric(
                    "Review Frequency",
                    round(
                        row["review_frequency"],
                        2
                    )
                )

        # ===== Trust Level =====

        st.subheader(
            "User Trust Level"
        )

        st.progress(trust)

        if trust >= 0.8:

            st.success(
                "Highly Trusted User"
            )

        elif trust >= 0.5:

            st.warning(
                "Medium Trust User"
            )

        else:

            st.error(
                "Potential Risk User"
            )

# TAB 2

with tab2:

    st.header("Recommendation System")

    user_id = st.selectbox(
        "Choose User ID",
        sorted(user_item.index),
        key="recommend_user"
    )

    if st.button(
        "Recommend",
        key="recommend_btn"
    ):

        recs = recommend_products(user_id)

        st.subheader(
            "Top 5 Recommended Products"
        )

        for i, (product, score) in enumerate(
            recs,
            start=1
        ):
            st.write(
                f"{i}. {product} | Score = {score:.2f}"
            )