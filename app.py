
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from io import BytesIO

st.set_page_config(
    page_title="EduMetric",
    page_icon="📘",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at 80% 0%,#172b49,#0b1120 48%);
    color: #e5e7eb;
}
[data-testid="stSidebar"] {
    background: #111c31;
}
.block-container {
    max-width: 1450px;
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    background: #14233a;
    border: 1px solid #2b4162;
    padding: 16px;
    border-radius: 15px;
}
[data-testid="stMetricValue"] {
    color: #67e8f9;
}
h1,h2,h3 {
    color: #f8fafc;
}
.stButton>button,.stDownloadButton>button {
    background: linear-gradient(90deg,#2563eb,#0891b2);
    color: white;
    border: 0;
    border-radius: 9px;
}
.hero {
    padding: 24px;
    border: 1px solid #2b4162;
    border-radius: 18px;
    background: linear-gradient(110deg,#14243c,#102b40);
}
.muted {
    color: #9caec5;
}
</style>
""", unsafe_allow_html=True)

REQUIRED = [
    "Attendance_%",
    "Study_Hours_Week",
    "Assignment_Score",
    "Final_Marks"
]

# SAMPLE DATA

def demo():
    return pd.DataFrame({
        "Student_ID": [f"STU{i:03d}" for i in range(1,31)],
        "Name": [f"Student {i}" for i in range(1,31)],
        "Department": ["CSE","AI&DS","IT"]*10,
        "Attendance_%": [
            92,78,65,88,71,95,59,83,76,90,
            68,87,94,73,81,62,89,77,96,70,
            85,66,91,79,58,93,74,86,69,82
        ],
        "Study_Hours_Week": [
            12,8,5,11,7,14,4,9,8,13,
            6,10,15,7,9,5,12,8,16,6,
            11,5,13,9,4,14,7,10,6,9
        ],
        "Assignment_Score": [
            88,72,55,84,68,95,48,79,74,91,
            61,82,97,69,80,52,89,75,98,64,
            86,57,92,77,45,94,67,83,59,78
        ],
        "Final_Marks": [
            86,71,54,82,66,94,46,78,73,90,
            60,81,96,67,79,50,88,74,97,62,
            85,56,91,76,43,93,65,82,58,77
        ]
    })


# DATA CLEANING

def clean(d):
    d = d.copy()

    for c in REQUIRED:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    d = d.dropna(subset=REQUIRED)

    for c in ["Attendance_%", "Assignment_Score", "Final_Marks"]:
        d[c] = d[c].clip(0,100)

    if "Student_ID" not in d:
        d["Student_ID"] = [
            f"STU{i:03}" for i in range(1,len(d)+1)
        ]

    if "Name" not in d:
        d["Name"] = d.Student_ID

    if "Department" not in d:
        d["Department"] = "Other"

    d["Performance_Level"] = pd.cut(
        d.Final_Marks,
        [-0.01,49.99,74.99,100],
        labels=["Needs Support","Good","Excellent"]
    )

    return d.reset_index(drop=True)


# PDF REPORT

def pdf_report(r):
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate,Paragraph,Spacer,
        Table,TableStyle
    )
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet

    b = BytesIO()
    doc = SimpleDocTemplate(b,pagesize=A4)
    s = getSampleStyleSheet()

    story = [
        Paragraph("EduMetric - Student Performance Report",s["Title"]),
        Spacer(1,18)
    ]

    rows = [
        ["Student ID",str(r.Student_ID)],
        ["Name",str(r.Name)],
        ["Department",str(r.Department)],
        ["Attendance",f"{r['Attendance_%']:.1f}%"],
        ["Study hours/week",str(r.Study_Hours_Week)],
        ["Assignment score",str(r.Assignment_Score)],
        ["Final marks",str(r.Final_Marks)],
        ["Category",str(r.Performance_Level)]
    ]

    t = Table(rows,colWidths=[150,300])

    t.setStyle(TableStyle([
        ("GRID",(0,0),(-1,-1),.5,colors.grey),
        ("BACKGROUND",(0,0),(0,-1),colors.lightblue),
        ("PADDING",(0,0),(-1,-1),9)
    ]))

    story += [
        t,
        Spacer(1,18),
        Paragraph(
            "Generated for academic demonstration.",
            s["BodyText"]
        )
    ]

    doc.build(story)
    b.seek(0)
    return b


# SESSION DATA

if "records" not in st.session_state:
    st.session_state.records = demo()


# SIDEBAR

st.sidebar.title("📘 EduMetric")
st.sidebar.caption("STUDENT PERFORMANCE INTELLIGENCE")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Explore Analytics",
        "Student Management",
        "Student Reports",
        "Performance Prediction",
        "About"
    ]
)

with st.sidebar.expander("Dataset upload"):

    f = st.file_uploader("Upload CSV",type="csv")

    if f and st.button("Load CSV"):

        try:
            x = pd.read_csv(f)
            missing = [c for c in REQUIRED if c not in x]

            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                st.session_state.records = clean(x)
                st.success("Loaded successfully")
                st.rerun()

        except Exception as e:
            st.error(f"Unable to load CSV: {e}")

    if st.button("Restore sample data"):
        st.session_state.records = demo()
        st.rerun()


df = clean(st.session_state.records)


# HERO

st.markdown("""
<div class="hero">
    <h1>EduMetric</h1>
    <p class="muted">
    Student Performance Analytics & Prediction System
    </p>
</div>
""",unsafe_allow_html=True)


# OVERVIEW

if page == "Overview":

    a,b,c,d = st.columns(4)

    a.metric("Total students",len(df))
    b.metric("Average marks",f"{df.Final_Marks.mean():.1f}/100")
    c.metric("Attendance",f"{df['Attendance_%'].mean():.1f}%")
    d.metric("Study hours",f"{df.Study_Hours_Week.mean():.1f}/week")

    x,y = st.columns(2)

    with x:
        st.plotly_chart(
            px.histogram(
                df,
                x="Final_Marks",
                nbins=12,
                title="Final marks distribution",
                template="plotly_dark"
            ),
            use_container_width=True
        )

    with y:
        st.plotly_chart(
            px.pie(
                df,
                names="Performance_Level",
                title="Performance categories",
                hole=.5,
                template="plotly_dark"
            ),
            use_container_width=True
        )

    st.plotly_chart(
        px.scatter(
            df,
            x="Attendance_%",
            y="Final_Marks",
            color="Department",
            size="Study_Hours_Week",
            hover_name="Name",
            template="plotly_dark",
            title="Attendance vs marks"
        ),
        use_container_width=True
    )

    st.subheader("Students who may need support")

    st.dataframe(
        df[df.Final_Marks<50][
            ["Student_ID","Name","Department",
             "Final_Marks","Attendance_%"]
        ],
        use_container_width=True,
        hide_index=True
    )


# EXPLORE ANALYTICS

elif page == "Explore Analytics":

    deps = st.multiselect(
        "Departments",
        sorted(df.Department.astype(str).unique()),
        default=sorted(df.Department.astype(str).unique())
    )

    lo,hi = st.slider("Marks range",0,100,(0,100))

    v = df[
        df.Department.astype(str).isin(deps)
        & df.Final_Marks.between(lo,hi)
    ]

    st.dataframe(v,use_container_width=True,hide_index=True)

    x,y = st.columns(2)

    with x:
        st.plotly_chart(
            px.box(
                v,
                x="Department",
                y="Final_Marks",
                color="Department",
                template="plotly_dark"
            ),
            use_container_width=True
        )

    with y:
        st.plotly_chart(
            px.imshow(
                v[REQUIRED].corr(),
                text_auto=".2f",
                color_continuous_scale="Blues",
                title="Indicator correlation",
                template="plotly_dark"
            ),
            use_container_width=True
        )

    st.download_button(
        "Download filtered CSV",
        v.to_csv(index=False).encode(),
        "student_analysis.csv",
        "text/csv"
    )


# STUDENT MANAGEMENT

elif page == "Student Management":

    st.subheader("Student Management")

    with st.form("add"):

        c1,c2,c3 = st.columns(3)

        sid = c1.text_input("Student ID")
        name = c2.text_input("Name")
        dep = c3.selectbox(
            "Department",
            ["CSE","AI&DS","IT","Other"]
        )

        c4,c5,c6,c7 = st.columns(4)

        att = c4.number_input("Attendance %",0.,100.,80.)
        hrs = c5.number_input("Study hours/week",0.,60.,10.)
        ass = c6.number_input("Assignment score",0.,100.,75.)
        marks = c7.number_input("Final marks",0.,100.,75.)

        submitted = st.form_submit_button("Add student")

    if submitted:

        if not sid.strip() or not name.strip():
            st.error("Enter Student ID and name.")

        elif sid.strip() in df.Student_ID.astype(str).values:
            st.error("Student ID already exists.")

        else:

            new = pd.DataFrame([{
                "Student_ID":sid.strip(),
                "Name":name.strip(),
                "Department":dep,
                "Attendance_%":att,
                "Study_Hours_Week":hrs,
                "Assignment_Score":ass,
                "Final_Marks":marks
            }])

            st.session_state.records = pd.concat(
                [
                    df.drop(columns=["Performance_Level"]),
                    new
                ],
                ignore_index=True
            )

            st.success("Added")
            st.rerun()

    if len(df):

        target = st.selectbox(
            "Student to remove",
            df.Student_ID.astype(str).tolist()
        )

        if st.button("Remove selected student"):

            st.session_state.records = df[
                df.Student_ID.astype(str)!=target
            ].drop(columns=["Performance_Level"])

            st.rerun()

    st.dataframe(df,use_container_width=True,hide_index=True)

    st.download_button(
        "Download data backup CSV",
        df.drop(columns=["Performance_Level"]).to_csv(
            index=False
        ).encode(),
        "student_data_backup.csv",
        "text/csv"
    )


# STUDENT REPORTS

elif page == "Student Reports":

    if df.empty:
        st.warning("No student records available.")

    else:
        sid = st.selectbox(
            "Select student",
            df.Student_ID.astype(str).tolist()
        )

        r = df[df.Student_ID.astype(str)==sid].iloc[0]

        c1,c2,c3 = st.columns(3)

        c1.metric("Final marks",f"{r.Final_Marks}/100")
        c2.metric("Attendance",f"{r['Attendance_%']}%")
        c3.metric("Category",str(r.Performance_Level))

        st.plotly_chart(
            px.bar(
                pd.DataFrame({
                    "Metric":["Attendance","Assignment","Final marks"],
                    "Score":[
                        r["Attendance_%"],
                        r.Assignment_Score,
                        r.Final_Marks
                    ]
                }),
                x="Metric",
                y="Score",
                color="Metric",
                template="plotly_dark"
            ),
            use_container_width=True
        )

        try:
            st.download_button(
                "Download PDF report",
                pdf_report(r),
                f"EduMetric_{sid}.pdf",
                "application/pdf"
            )

        except Exception as e:
            st.warning("PDF generation unavailable: "+str(e))


# PERFORMANCE PREDICTION

elif page == "Performance Prediction":

    st.caption(
        "Educational estimate only — not a guaranteed result."
    )

    if len(df)<8:
        st.warning("At least 8 rows are recommended.")

    else:

        X = df[
            ["Attendance_%","Study_Hours_Week","Assignment_Score"]
        ]

        y = df.Final_Marks

        xt,xv,yt,yv = train_test_split(
            X,y,
            test_size=.25,
            random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=150,
            random_state=42
        ).fit(xt,yt)

        pred = model.predict(xv)

        a,b = st.columns(2)

        a.metric(
            "Mean absolute error",
            f"{mean_absolute_error(yv,pred):.2f}"
        )

        b.metric(
            "Test R²",
            f"{r2_score(yv,pred):.2f}"
        )

        c1,c2,c3 = st.columns(3)

        att = c1.slider("Attendance %",0,100,80)
        hrs = c2.slider("Study hours/week",0,40,10)
        ass = c3.slider("Assignment score",0,100,75)

        if st.button("Predict marks"):

            score = float(np.clip(
                model.predict(
                    pd.DataFrame(
                        [[att,hrs,ass]],
                        columns=X.columns
                    )
                )[0],
                0,100
            ))

            st.success(
                f"Estimated final marks: {score:.1f}/100"
            )

            st.progress(int(score))

        st.plotly_chart(
            px.bar(
                pd.DataFrame({
                    "Feature":X.columns,
                    "Importance":model.feature_importances_
                }),
                x="Importance",
                y="Feature",
                orientation="h",
                template="plotly_dark"
            ),
            use_container_width=True
        )


# ABOUT

else:

    st.subheader("Project information")

    st.write("""
    EduMetric is a B.Tech Data Science & Analytics prototype
    demonstrating data cleaning, visualization, record
    management, PDF reporting and regression.
    """)

    st.markdown("""
    **Required CSV columns:**

    `Attendance_%`, `Study_Hours_Week`,
    `Assignment_Score`, `Final_Marks`.

    Optional: `Student_ID`, `Name`, `Department`.

    **Data storage:** Uploaded and edited records last only
    for the current running session. Download the CSV backup
    to preserve changes.

    **Privacy:** Sample records are synthetic. Use anonymized
    data and do not rely on predictions alone for student decisions.
    """)

    st.dataframe(df,use_container_width=True,hide_index=True)


# FOOTER

st.markdown("---")

st.caption(
    "EduMetric • B.Tech Project • Python | Streamlit | "
    "Pandas | Plotly | Scikit-learn"
)
