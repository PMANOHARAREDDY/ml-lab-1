# dashboard.py  – Streamlit EDA dashboard for Student_Placement_Skills_2025.csv

import pandas as pd
import numpy as np
import streamlit as st
import seaborn as sns
import matplotlib.pyplot as plt

st.set_page_config(page_title="Student Placement EDA", layout="wide")

@st.cache_data
def load_data():
    df = pd.read_csv("Student_Placement_Skills_2025.csv")
    df["Placement_Flag"] = df["Placement_Offer"].map({"Yes": 1, "No": 0})
    return df

df = load_data()

st.title("Student Placement & Skills – EDA Dashboard")

# =======================================
# Sidebar filters
# =======================================
st.sidebar.header("Filters")

degree_options = ["All"] + sorted(df["Degree"].unique().tolist())
selected_degree = st.sidebar.selectbox("Degree", degree_options)

gender_options = ["All"] + sorted(df["Gender"].unique().tolist())
selected_gender = st.sidebar.selectbox("Gender", gender_options)

placement_options = ["All", "Yes", "No"]
selected_placement = st.sidebar.selectbox("Placement Offer", placement_options)

# Filter dataframe
filtered_df = df.copy()
if selected_degree != "All":
    filtered_df = filtered_df[filtered_df["Degree"] == selected_degree]
if selected_gender != "All":
    filtered_df = filtered_df[filtered_df["Gender"] == selected_gender]
if selected_placement != "All":
    filtered_df = filtered_df[filtered_df["Placement_Offer"] == selected_placement]

st.sidebar.write(f"Rows after filter: {filtered_df.shape[0]}")

# =======================================
# Top-level KPIs
# =======================================
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Students", df.shape[0])
with col2:
    st.metric("Placed Students", int(df["Placement_Flag"].sum()))
with col3:
    st.metric("Overall Placement Rate", f"{df['Placement_Flag'].mean():.1%}")
with col4:
    st.metric("Avg Salary (Placed)", f"{df[df['Placement_Offer']=='Yes']['Salary_Offered_USD'].mean():.0f}")

st.markdown("---")

# =======================================
# 1. Distribution plots (left) & counts (right)
# =======================================
st.header("Distributions & Counts (Filtered Data)")

left, right = st.columns(2)

num_cols = [
    "Age",
    "CGPA",
    "Internships_Count",
    "Projects_Count",
    "Certifications_Count",
    "Technical_Skills_Score_100",
    "Communication_Skills_Score_100",
    "Aptitude_Test_Score_100",
    "Salary_Offered_USD",
]
cat_cols = ["Gender", "Degree", "Placement_Offer"]

with left:
    st.subheader("Numeric distribution")
    num_choice = st.selectbox("Numeric column", num_cols, key="numeric_dist")
    fig, ax = plt.subplots()
    sns.histplot(filtered_df[num_choice], kde=True, bins=20, ax=ax)
    ax.set_title(f"Distribution of {num_choice}")
    st.pyplot(fig)

with right:
    st.subheader("Categorical counts")
    cat_choice = st.selectbox("Categorical column", cat_cols, key="cat_count")
    fig, ax = plt.subplots()
    order = filtered_df[cat_choice].value_counts().index
    sns.countplot(data=filtered_df, x=cat_choice, order=order, ax=ax)
    ax.set_title(f"Count of {cat_choice}")
    ax.set_ylabel("Count")
    st.pyplot(fig)

st.markdown("---")

# =======================================
# 2. Placement analysis
# =======================================
st.header("Placement Analysis")

colA, colB = st.columns(2)

with colA:
    st.subheader("Placement rate by Degree")
    placement_by_degree = (
        filtered_df.groupby("Degree")["Placement_Flag"]
        .mean()
        .sort_values(ascending=False)
    )
    st.dataframe(placement_by_degree.rename("Placement_Rate").to_frame())
    fig, ax = plt.subplots()
    sns.barplot(x=placement_by_degree.index, y=placement_by_degree.values, ax=ax)
    ax.set_title("Placement Rate by Degree")
    ax.set_ylabel("Placement Rate")
    ax.set_ylim(0, 1)
    ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)

with colB:
    st.subheader("Placement rate by Gender")
    placement_by_gender = filtered_df.groupby("Gender")["Placement_Flag"].mean()
    st.dataframe(placement_by_gender.rename("Placement_Rate").to_frame())
    fig, ax = plt.subplots()
    sns.barplot(x=placement_by_gender.index, y=placement_by_gender.values, ax=ax)
    ax.set_title("Placement Rate by Gender")
    ax.set_ylabel("Placement Rate")
    ax.set_ylim(0, 1)
    st.pyplot(fig)

st.subheader("CGPA and Salary vs Placement")

colC, colD = st.columns(2)

with colC:
    fig, ax = plt.subplots()
    sns.boxplot(data=filtered_df, x="Placement_Offer", y="CGPA", ax=ax)
    ax.set_title("CGPA vs Placement Offer")
    st.pyplot(fig)

with colD:
    fig, ax = plt.subplots()
    sns.boxplot(data=filtered_df, x="Placement_Offer", y="Salary_Offered_USD", ax=ax)
    ax.set_title("Salary Offered vs Placement Offer")
    st.pyplot(fig)

st.markdown("---")

# =======================================
# 3. Skills vs Placement
# =======================================
st.header("Skills vs Placement")

skill_cols = [
    "Technical_Skills_Score_100",
    "Communication_Skills_Score_100",
    "Aptitude_Test_Score_100",
]

skill_choice = st.selectbox("Skill column", skill_cols, key="skill_vs_place")

fig, ax = plt.subplots()
sns.boxplot(data=filtered_df, x="Placement_Offer", y=skill_choice, ax=ax)
ax.set_title(f"{skill_choice} vs Placement Offer")
st.pyplot(fig)

st.markdown("---")

# =======================================
# 4. Salary analysis
# =======================================
st.header("Salary Analysis (Filtered Data)")

colS1, colS2 = st.columns(2)

with colS1:
    st.subheader("Salary distribution (all filtered)")
    fig, ax = plt.subplots()
    sns.histplot(filtered_df["Salary_Offered_USD"], kde=True, bins=20, ax=ax)
    ax.set_title("Salary Distribution (Filtered)")
    st.pyplot(fig)

with colS2:
    st.subheader("Salary distribution (placed only)")
    placed = filtered_df[filtered_df["Placement_Offer"] == "Yes"]
    if not placed.empty:
        fig, ax = plt.subplots()
        sns.histplot(placed["Salary_Offered_USD"], kde=True, bins=20, ax=ax)
        ax.set_title("Salary Distribution (Placed, Filtered)")
        st.pyplot(fig)
    else:
        st.info("No placed students in current filter.")

st.subheader("Salary by Degree and Gender")

colS3, colS4 = st.columns(2)

with colS3:
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.boxplot(data=filtered_df, x="Degree", y="Salary_Offered_USD", ax=ax)
    ax.set_title("Salary by Degree")
    ax.tick_params(axis="x", rotation=45)
    st.pyplot(fig)

with colS4:
    fig, ax = plt.subplots()
    sns.boxplot(data=filtered_df, x="Gender", y="Salary_Offered_USD", ax=ax)
    ax.set_title("Salary by Gender")
    st.pyplot(fig)

st.markdown("---")

# =======================================
# 5. Correlation analysis
# =======================================
st.header("Correlation Analysis")

corr_cols = [
    "Age",
    "CGPA",
    "Internships_Count",
    "Projects_Count",
    "Certifications_Count",
    "Technical_Skills_Score_100",
    "Communication_Skills_Score_100",
    "Aptitude_Test_Score_100",
    "Salary_Offered_USD",
    "Placement_Flag",
]

corr = filtered_df[corr_cols].corr()
st.dataframe(corr)

fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", square=True, ax=ax)
ax.set_title("Correlation Heatmap")
st.pyplot(fig)

st.markdown("---")

# =======================================
# 6. Degree- & gender-wise profiles
# =======================================
st.header("Degree & Gender Profiles")

degree_profile = filtered_df.groupby("Degree")[
    [
        "CGPA",
        "Internships_Count",
        "Projects_Count",
        "Technical_Skills_Score_100",
        "Communication_Skills_Score_100",
        "Aptitude_Test_Score_100",
        "Salary_Offered_USD",
        "Placement_Flag",
    ]
].mean()

st.subheader("Degree-wise profile (means)")
st.dataframe(degree_profile)

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(degree_profile, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax)
ax.set_title("Average Metrics by Degree")
st.pyplot(fig)

gender_profile = filtered_df.groupby("Gender")[
    [
        "CGPA",
        "Internships_Count",
        "Projects_Count",
        "Technical_Skills_Score_100",
        "Communication_Skills_Score_100",
        "Aptitude_Test_Score_100",
        "Salary_Offered_USD",
        "Placement_Flag",
    ]
].mean()

st.subheader("Gender-wise profile (means)")
st.dataframe(gender_profile)

fig, ax = plt.subplots(figsize=(6, 4))
sns.heatmap(gender_profile, annot=True, fmt=".1f", cmap="PuBuGn", ax=ax)
ax.set_title("Average Metrics by Gender")
st.pyplot(fig)

st.markdown("Dashboard ready. Use filters in the sidebar to explore different subsets of students.")
