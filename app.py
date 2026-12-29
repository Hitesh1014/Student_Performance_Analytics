import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from io import BytesIO

st.set_page_config(page_title="EduMetric | Student Analytics", page_icon="📊", layout="wide")

st.markdown("""
<style>
.stApp {background: #0b1120; color: #e5e7eb;}
[data-testid="stSidebar"] {background: #111827;}
.block-container {padding-top: 2rem; max-width: 1450px;}
h1,h2,h3 {color:#f8fafc;}
div[data-testid="stMetric"] {background:#111c31;border:1px solid #24334d;padding:16px;border-radius:14px;}
div[data-testid="stMetric"] label {color:#94a3b8;}
div[data-testid="stMetric"] [data-testid="stMetricValue"] {color:#67e8f9;}
.stButton>button {background:#2563eb;color:white;border:0;border-radius:9px;}
.small-muted {color:#94a3b8;}
</style>
""", unsafe_allow_html=True)

DEFAULT = pd.DataFrame({
    "Student_ID":[f"STU{i:03d}" for i in range(1,31)],
    "Name":[f"Student {i}" for i in range(1,31)],
    "Department":["CSE","AI&DS","IT"]*10,
    "Attendance_%":[92,78,65,88,71,95,59,83,76,90,68,87,94,73,81,62,89,77,96,70,85,66,91,79,58,93,74,86,69,82],
    "Study_Hours_Week":[12,8,5,11,7,14,4,9,8,13,6,10,15,7,9,5,12,8,16,6,11,5,13,9,4,14,7,10,6,9],
    "Assignment_Score":[88,72,55,84,68,95,48,79,74,91,61,82,97,69,80,52,89,75,98,64,86,57,92,77,45,94,67,83,59,78],
    "Final_Marks":[86,71,54,82,66,94,46,78,73,90,60,81,96,67,79,50,88,74,97,62,85,56,91,76,43,93,65,82,58,77]
})
REQUIRED = ["Attendance_%","Study_Hours_Week","Assignment_Score","Final_Marks"]

def clean_data(df):
    df=df.copy()
    for c in REQUIRED:
        if c in df.columns: df[c]=pd.to_numeric(df[c], errors="coerce")
    df=df.dropna(subset=[c for c in REQUIRED if c in df.columns])
    return df

st.sidebar.title("📊 EduMetric")
st.sidebar.caption("Student Performance Analytics")
page=st.sidebar.radio("NAVIGATION", ["Overview","Explore Data","Student Lookup","Performance Prediction","About Project"])
st.sidebar.markdown("---")
st.sidebar.caption("B.Tech CSE | Data Science & Analytics")

st.title("EduMetric")
st.markdown("<p class='small-muted'>Student Performance Analytics & Prediction System</p>", unsafe_allow_html=True)

uploaded=st.sidebar.file_uploader("Upload student CSV (optional)", type=["csv"])
if uploaded:
    try:
        raw=pd.read_csv(uploaded)
        st.sidebar.success("CSV uploaded")
    except Exception as e:
        st.sidebar.error(f"Could not read CSV: {e}")
        raw=DEFAULT.copy()
else:
    raw=DEFAULT.copy()

df=clean_data(raw)
missing=[c for c in REQUIRED if c not in df.columns]
if missing:
    st.error("Your CSV is missing required columns: "+", ".join(missing))
    st.info("Required columns: Attendance_%, Study_Hours_Week, Assignment_Score, Final_Marks. Optional: Student_ID, Name, Department.")
    st.stop()
if df.empty:
    st.error("No valid rows found. Check that the required columns contain numeric values.")
    st.stop()
if "Student_ID" not in df: df["Student_ID"]=[f"STU{i:03d}" for i in range(1,len(df)+1)]
if "Name" not in df: df["Name"]=df["Student_ID"]
if "Department" not in df: df["Department"]="Not specified"
df["Performance_Level"]=pd.cut(df["Final_Marks"], bins=[-0.01,49.99,74.99,100], labels=["Needs Support","Good","Excellent"])

if page=="Overview":
    st.subheader("Academic overview")
    a,b,c,d=st.columns(4)
    a.metric("Students",f"{len(df):,}")
    b.metric("Average marks",f"{df.Final_Marks.mean():.1f}/100")
    c.metric("Avg. attendance",f"{df['Attendance_%'].mean():.1f}%")
    d.metric("Avg. study hours",f"{df.Study_Hours_Week.mean():.1f} hrs/week")
    left,right=st.columns(2)
    with left:
        st.markdown("### Marks distribution")
        fig=px.histogram(df,x="Final_Marks",nbins=12,color_discrete_sequence=["#38bdf8"])
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=330)
        st.plotly_chart(fig,use_container_width=True)
    with right:
        st.markdown("### Performance categories")
        counts=df["Performance_Level"].value_counts().rename_axis("Level").reset_index(name="Students")
        fig=px.pie(counts,names="Level",values="Students",hole=.55,color_discrete_sequence=["#f59e0b","#3b82f6","#22c55e"])
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",height=330)
        st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Attendance and marks")
    fig=px.scatter(df,x="Attendance_%",y="Final_Marks",color="Department",hover_name="Name",size="Study_Hours_Week")
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",height=380)
    st.plotly_chart(fig,use_container_width=True)
    st.markdown("### Students who may need academic support")
    support=df[df.Final_Marks<50][["Student_ID","Name","Department","Attendance_%","Final_Marks"]]
    if support.empty: st.success("No students are currently below 50 marks in this dataset.")
    else: st.dataframe(support,use_container_width=True,hide_index=True)

elif page=="Explore Data":
    st.subheader("Explore and filter student records")
    dep=st.multiselect("Department",sorted(df.Department.astype(str).unique()),default=sorted(df.Department.astype(str).unique()))
    low,high=st.slider("Final marks range",0,100,(0,100))
    filtered=df[df.Department.astype(str).isin(dep)&df.Final_Marks.between(low,high)]
    st.caption(f"{len(filtered)} of {len(df)} records")
    st.dataframe(filtered,use_container_width=True,hide_index=True)
    st.markdown("### Subject-independent academic indicators")
    fig=px.box(filtered,x="Department",y="Final_Marks",color="Department")
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig,use_container_width=True)
    st.download_button("Download filtered data",filtered.to_csv(index=False).encode("utf-8"),"student_analysis.csv","text/csv")

elif page=="Student Lookup":
    st.subheader("Individual student profile")
    choices=df["Student_ID"].astype(str).tolist()
    sid=st.selectbox("Choose student",choices,format_func=lambda x: f"{x} — {df.loc[df.Student_ID.astype(str)==x,'Name'].iloc[0]}")
    row=df[df.Student_ID.astype(str)==sid].iloc[0]
    x1,x2,x3=st.columns(3)
    x1.metric("Final marks",f"{row.Final_Marks:.0f}/100")
    x2.metric("Attendance",f"{row['Attendance_%']:.0f}%")
    x3.metric("Study hours",f"{row.Study_Hours_Week:.1f}/week")
    st.markdown("### Academic indicators")
    chart=pd.DataFrame({"Indicator":["Attendance (%)","Assignment score","Final marks"],"Score":[row["Attendance_%"],row.Assignment_Score,row.Final_Marks]})
    fig=px.bar(chart,x="Indicator",y="Score",text_auto=".0f",color="Indicator",color_discrete_sequence=["#38bdf8","#818cf8","#34d399"])
    fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",showlegend=False,yaxis_range=[0,100])
    st.plotly_chart(fig,use_container_width=True)
    st.info(f"Performance category: {row.Performance_Level}")

elif page=="Performance Prediction":
    st.subheader("Estimate academic performance")
    st.write("A Random Forest regression model is trained on the currently loaded dataset. Use the estimate as a learning demonstration, not as a formal academic decision.")
    features=["Attendance_%","Study_Hours_Week","Assignment_Score"]
    if len(df)<8:
        st.warning("At least 8 valid student records are recommended to train this demonstration model.")
    else:
        X=df[features]; y=df["Final_Marks"]
        X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.25,random_state=42)
        model=RandomForestRegressor(n_estimators=150,random_state=42)
        model.fit(X_train,y_train)
        pred=model.predict(X_test)
        m1,m2=st.columns(2)
        m1.metric("Mean absolute error",f"{mean_absolute_error(y_test,pred):.2f} marks")
        m2.metric("Test R²",f"{r2_score(y_test,pred):.2f}")
        st.caption("Metrics are calculated on a small holdout sample and may vary with the uploaded dataset.")
        st.markdown("### Try a sample prediction")
        p1,p2,p3=st.columns(3)
        attendance=p1.slider("Attendance (%)",0,100,80)
        hours=p2.slider("Study hours per week",0,40,10)
        assignment=p3.slider("Assignment score",0,100,75)
        if st.button("Estimate final marks"):
            estimate=float(model.predict(pd.DataFrame([[attendance,hours,assignment]],columns=features))[0])
            estimate=float(np.clip(estimate,0,100))
            st.success(f"Estimated final marks: {estimate:.1f} / 100")
            st.progress(int(estimate))
            st.caption("This is an educational estimate, not a guaranteed result.")
        importances=pd.DataFrame({"Feature":features,"Importance":model.feature_importances_}).sort_values("Importance",ascending=False)
        st.markdown("### Model feature importance")
        fig=px.bar(importances,x="Importance",y="Feature",orientation="h",color="Importance",color_continuous_scale="Blues")
        fig.update_layout(template="plotly_dark",paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig,use_container_width=True)

else:
    st.subheader("About EduMetric")
    st.write("EduMetric is a beginner-level academic project demonstrating data cleaning, exploratory data analysis, visualization, filtering and supervised machine learning.")
    st.markdown("""
    **Project objectives**
    - Convert student records into useful summaries.
    - Visualize marks, attendance and study patterns.
    - Highlight records that may benefit from additional academic support.
    - Demonstrate regression-based performance estimation.

    **Dataset columns**
    - `Student_ID`, `Name`, `Department`
    - `Attendance_%`, `Study_Hours_Week`
    - `Assignment_Score`, `Final_Marks`

    **Important:** The included dataset is synthetic sample data created for demonstration. Replace it with authorized, anonymized data for a real study. Do not use predictions as the sole basis for decisions about students.
    """)
    st.markdown("### Preview dataset")
    st.dataframe(df,use_container_width=True,hide_index=True)

st.markdown("---")
st.caption("EduMetric • B.Tech Academic Project Prototype • Built with Python, Streamlit, Pandas, Plotly and Scikit-learn")
