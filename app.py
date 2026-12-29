import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import sqlite3
import hashlib
import secrets
import os

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from io import BytesIO

# ==========================================
# EDUMETRIC - STUDENT PERFORMANCE ANALYTICS
# ==========================================

st.set_page_config(
    page_title="EduMetric",
    page_icon="📘",
    layout="wide"
)

DB = "edumetric.db"

# ==========================================
# DESIGN
# ==========================================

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
.stButton>button,
.stDownloadButton>button {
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

# ==========================================
# DATABASE
# ==========================================

def get_db():
    return sqlite3.connect(DB)

def init_db():
    with get_db() as conn:
        conn.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL,
            role TEXT NOT NULL,
            student_id TEXT UNIQUE
        )
        """)

init_db()

# ==========================================
# PASSWORD SECURITY
# ==========================================

def hash_password(password, salt):
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode(),
        salt.encode(),
        310000
    ).hex()

def create_user(username, password, role, student_id=None):
    salt = secrets.token_hex(16)
    password_hash = hash_password(password, salt)

    try:
        with get_db() as conn:
            conn.execute("""
            INSERT INTO users
            (username, password_hash, salt, role, student_id)
            VALUES (?, ?, ?, ?, ?)
            """, (
                username.lower().strip(),
                password_hash,
                salt,
                role,
                student_id
            ))
        return True
    except sqlite3.IntegrityError:
        return False

def authenticate(username, password):
    with get_db() as conn:
        user = conn.execute("""
        SELECT username, password_hash, salt, role, student_id
        FROM users WHERE username = ?
        """, (username.lower().strip(),)).fetchone()

    if user:
        entered_hash = hash_password(password, user[2])
        if secrets.compare_digest(entered_hash, user[1]):
            return {
                "username": user[0],
                "role": user[3],
                "student_id": user[4]
            }

    return None

# ==========================================
# ADMIN ACCOUNT
# ==========================================

# Set these in Streamlit secrets for deployment.
# Defaults are for local demonstration only.

try:
    ADMIN_USERNAME = st.secrets["ADMIN_USERNAME"]
    ADMIN_PASSWORD = st.secrets["ADMIN_PASSWORD"]
except Exception:
    ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
    ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "EduMetric@123")

with get_db() as conn:
    admin_exists = conn.execute(
        "SELECT id FROM users WHERE username = ?",
        (ADMIN_USERNAME.lower(),)
    ).fetchone()

if not admin_exists:
    create_user(ADMIN_USERNAME, ADMIN_PASSWORD, "admin")

# ==========================================
# SAMPLE DATA
# ==========================================

def demo():
    return pd.DataFrame({
        "Student_ID": [f"STU{i:03d}" for i in range(1, 31)],
        "Name": [f"Student {i}" for i in range(1, 31)],
        "Department": ["CSE", "AI&DS", "IT"] * 10,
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

def clean(d):
    d = d.copy()

    for c in REQUIRED:
        d[c] = pd.to_numeric(d[c], errors="coerce")

    d = d.dropna(subset=REQUIRED)

    for c in ["Attendance_%", "Assignment_Score", "Final_Marks"]:
        d[c] = d[c].clip(0, 100)

    if "Student_ID" not in d:
        d["Student_ID"] = [
            f"STU{i:03}" for i in range(1, len(d)+1)
        ]

    if "Name" not in d:
        d["Name"] = d["Student_ID"]

    if "Department" not in d:
        d["Department"] = "Other"

    d["Student_ID"] = d["Student_ID"].astype(str).str.strip()

    d["Performance_Level"] = pd.cut(
        d.Final_Marks,
        [-0.01, 49.99, 74.99, 100],
        labels=["Needs Support", "Good", "Excellent"]
    )

    return d.reset_index(drop=True)

if "records" not in st.session_state:
    st.session_state.records = demo()

# ==========================================
# SESSION
# ==========================================

if "user" not in st.session_state:
    st.session_state.user = None

# ==========================================
# PDF REPORT
# ==========================================

def pdf_report(r):
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer,
        Table, TableStyle
    )
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet

    b = BytesIO()
    doc = SimpleDocTemplate(b, pagesize=A4)
    styles = getSampleStyleSheet()

    story = [
        Paragraph("EduMetric - Student Performance Report", styles["Title"]),
        Spacer(1, 18)
    ]

    rows = [
        ["Student ID", str(r.Student_ID)],
        ["Name", str(r.Name)],
        ["Department", str(r.Department)],
        ["Attendance", f"{r['Attendance_%']:.1f}%"],
        ["Study hours/week", str(r.Study_Hours_Week)],
        ["Assignment score", str(r.Assignment_Score)],
        ["Final marks", str(r.Final_Marks)],
        ["Category", str(r.Performance_Level)]
    ]

    table = Table(rows, colWidths=[150, 300])
    table.setStyle(TableStyle([
        ("GRID", (0,0), (-1,-1), .5, colors.grey),
        ("BACKGROUND", (0,0), (0,-1), colors.lightblue),
        ("PADDING", (0,0), (-1,-1), 9)
    ]))

    story.extend([
        table,
        Spacer(1, 18),
        Paragraph(
            "Generated for academic demonstration.",
            styles["BodyText"]
        )
    ])

    doc.build(story)
    b.seek(0)
    return b

# ==========================================
# LOGIN PAGE
# ==========================================

def login_page():

    st.markdown("""
    <div class="hero">
        <h1>📘 EduMetric</h1>
        <p class="muted">
        Student Performance Analytics & Prediction System
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    left, center, right = st.columns([1, 1.5, 1])

    with center:

        st.markdown("### Welcome to EduMetric")

        login_tab, register_tab = st.tabs([
            "🔐 Login",
            "📝 Student Registration"
        ])

        with login_tab:

            role = st.selectbox(
                "Login as",
                ["Admin", "Student"]
            )

            username = st.text_input(
                "Username",
                key="login_username"
            )

            password = st.text_input(
                "Password",
                type="password",
                key="login_password"
            )

            if st.button("Sign In", use_container_width=True):

                user = authenticate(username, password)

                if user is None:
                    st.error("Invalid username or password.")

                elif user["role"] != role.lower():
                    st.error("Please select the correct account type.")

                else:
                    st.session_state.user = user
                    st.success("Login successful!")
                    st.rerun()

        with register_tab:

            st.subheader("Create Student Account")

            st.info(
                "Your Student ID must already exist in the EduMetric dataset."
            )

            new_username = st.text_input(
                "Create username",
                key="new_username"
            )

            student_id = st.text_input(
                "Student ID",
                key="register_id"
            )

            new_password = st.text_input(
                "Create password",
                type="password",
                key="new_password"
            )

            confirm_password = st.text_input(
                "Confirm password",
                type="password",
                key="confirm_password"
            )

            if st.button(
                "Register Account",
                use_container_width=True
            ):

                current_df = clean(st.session_state.records)

                valid_ids = current_df.Student_ID.astype(str).tolist()

                if not new_username.strip() or not student_id.strip():
                    st.error("Please fill in all fields.")

                elif student_id.strip() not in valid_ids:
                    st.error("Student ID not found in the dataset.")

                elif len(new_password) < 8:
                    st.error("Password must contain at least 8 characters.")

                elif new_password != confirm_password:
                    st.error("Passwords do not match.")

                else:
                    result = create_user(
                        new_username,
                        new_password,
                        "student",
                        student_id.strip()
                    )

                    if result:
                        st.success(
                            "Registration successful! You can now log in."
                        )
                    else:
                        st.error(
                            "Username or Student ID already registered."
                        )

# ==========================================
# LOGOUT AND SIDEBAR
# ==========================================

if st.session_state.user is None:

    login_page()
    st.stop()

user = st.session_state.user
is_admin = user["role"] == "admin"

df = clean(st.session_state.records)

st.sidebar.title("📘 EduMetric")
st.sidebar.caption("STUDENT PERFORMANCE INTELLIGENCE")

st.sidebar.success(
    f"Logged in: {user['username']}"
)

st.sidebar.caption(
    f"Role: {user['role'].title()}"
)

if st.sidebar.button("🚪 Logout", use_container_width=True):
    st.session_state.user = None
    st.rerun()

st.sidebar.divider()

# ==========================================
# NAVIGATION
# ==========================================

if is_admin:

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

        f = st.file_uploader(
            "Upload CSV",
            type="csv"
        )

        if f and st.button("Load CSV"):

            x = pd.read_csv(f)
            missing = [c for c in REQUIRED if c not in x]

            if missing:
                st.error("Missing columns: " + ", ".join(missing))
            else:
                st.session_state.records = clean(x)
                st.success("Dataset loaded.")
                st.rerun()

        if st.button("Restore sample data"):
            st.session_state.records = demo()
            st.rerun()

else:
    page = "My Student Dashboard"

# ==========================================
# HERO
# ==========================================

st.markdown("""
<div class="hero">
    <h1>EduMetric</h1>
    <p class="muted">
    Student Performance Analytics & Prediction System
    </p>
</div>
""", unsafe_allow_html=True)

# ==========================================
# ADMIN OVERVIEW
# ==========================================

if page == "Overview":

    a, b, c, d = st.columns(4)

    a.metric("Total Students", len(df))
    b.metric("Average Marks", f"{df.Final_Marks.mean():.1f}/100")
    c.metric("Attendance", f"{df['Attendance_%'].mean():.1f}%")
    d.metric("Study Hours", f"{df.Study_Hours_Week.mean():.1f}/week")

    x, y = st.columns(2)

    with x:
        st.plotly_chart(
            px.histogram(
                df,
                x="Final_Marks",
                nbins=12,
                title="Final Marks Distribution",
                template="plotly_dark"
            ),
            use_container_width=True
        )

    with y:
        st.plotly_chart(
            px.pie(
                df,
                names="Performance_Level",
                title="Performance Categories",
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
            title="Attendance vs Marks"
        ),
        use_container_width=True
    )

    st.subheader("Students Who May Need Support")

    st.dataframe(
        df[df.Final_Marks < 50][
            ["Student_ID", "Name", "Department",
             "Final_Marks", "Attendance_%"]
        ],
        use_container_width=True,
        hide_index=True
    )

# ==========================================
# ANALYTICS
# ==========================================

elif page == "Explore Analytics":

    deps = st.multiselect(
        "Departments",
        sorted(df.Department.astype(str).unique()),
        default=sorted(df.Department.astype(str).unique())
    )

    lo, hi = st.slider("Marks Range", 0, 100, (0, 100))

    v = df[
        df.Department.astype(str).isin(deps)
        & df.Final_Marks.between(lo, hi)
    ]

    st.dataframe(v, use_container_width=True, hide_index=True)

    x, y = st.columns(2)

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
                title="Indicator Correlation",
                template="plotly_dark"
            ),
            use_container_width=True
        )

    st.download_button(
        "Download Filtered CSV",
        v.to_csv(index=False).encode(),
        "student_analysis.csv",
        "text/csv"
    )

# ==========================================
# STUDENT MANAGEMENT
# ==========================================

elif page == "Student Management":

    st.subheader("Student Management")

    with st.form("add_student"):

        st.write("Add New Student")

        c1, c2, c3 = st.columns(3)

        sid = c1.text_input("Student ID")
        name = c2.text_input("Name")

        dep = c3.selectbox(
            "Department",
            ["CSE", "AI&DS", "IT", "Other"]
        )

        c4, c5, c6, c7 = st.columns(4)

        att = c4.number_input("Attendance %", 0., 100., 80.)
        hrs = c5.number_input("Study Hours/Week", 0., 60., 10.)
        ass = c6.number_input("Assignment Score", 0., 100., 75.)
        marks = c7.number_input("Final Marks", 0., 100., 75.)

        submitted = st.form_submit_button("Add Student")

    if submitted:

        if not sid.strip() or not name.strip():
            st.error("Enter Student ID and Name.")

        elif sid.strip() in df.Student_ID.astype(str).values:
            st.error("Student ID already exists.")

        else:

            new = pd.DataFrame([{
                "Student_ID": sid.strip(),
                "Name": name.strip(),
                "Department": dep,
                "Attendance_%": att,
                "Study_Hours_Week": hrs,
                "Assignment_Score": ass,
                "Final_Marks": marks
            }])

            st.session_state.records = pd.concat(
                [
                    df.drop(columns=["Performance_Level"]),
                    new
                ],
                ignore_index=True
            )

            st.success("Student added.")
            st.rerun()

    st.divider()

    if len(df):

        target = st.selectbox(
            "Select Student to Remove",
            df.Student_ID.astype(str).tolist()
        )

        if st.button("Remove Selected Student"):

            st.session_state.records = df[
                df.Student_ID.astype(str) != target
            ].drop(columns=["Performance_Level"])

            st.rerun()

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download Data Backup CSV",
        df.drop(columns=["Performance_Level"]).to_csv(
            index=False
        ).encode(),
        "student_data_backup.csv",
        "text/csv"
    )

# ==========================================
# ADMIN STUDENT REPORTS
# ==========================================

elif page == "Student Reports":

    sid = st.selectbox(
        "Select Student",
        df.Student_ID.astype(str).tolist()
    )

    r = df[df.Student_ID.astype(str) == sid].iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Final Marks", f"{r.Final_Marks}/100")
    c2.metric("Attendance", f"{r['Attendance_%']}%")
    c3.metric("Category", str(r.Performance_Level))

    st.plotly_chart(
        px.bar(
            pd.DataFrame({
                "Metric": ["Attendance", "Assignment", "Final Marks"],
                "Score": [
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
            "Download PDF Report",
            pdf_report(r),
            f"EduMetric_{sid}.pdf",
            "application/pdf"
        )
    except Exception as e:
        st.warning("PDF generation unavailable: " + str(e))

# ==========================================
# PERFORMANCE PREDICTION
# ==========================================

elif page == "Performance Prediction":

    st.caption(
        "Educational estimate only — not a guaranteed result."
    )

    if len(df) < 8:
        st.warning("At least 8 rows are recommended.")

    else:

        X = df[
            ["Attendance_%", "Study_Hours_Week", "Assignment_Score"]
        ]

        y = df.Final_Marks

        xt, xv, yt, yv = train_test_split(
            X, y,
            test_size=.25,
            random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=150,
            random_state=42
        )

        model.fit(xt, yt)

        pred = model.predict(xv)

        a, b = st.columns(2)

        a.metric(
            "Mean Absolute Error",
            f"{mean_absolute_error(yv, pred):.2f}"
        )

        b.metric(
            "Test R²",
            f"{r2_score(yv, pred):.2f}"
        )

        c1, c2, c3 = st.columns(3)

        att = c1.slider("Attendance %", 0, 100, 80)
        hrs = c2.slider("Study Hours/Week", 0, 40, 10)
        ass = c3.slider("Assignment Score", 0, 100, 75)

        if st.button("Predict Marks"):

            score = float(np.clip(
                model.predict(
                    pd.DataFrame(
                        [[att, hrs, ass]],
                        columns=X.columns
                    )
                )[0],
                0, 100
            ))

            st.success(
                f"Estimated Final Marks: {score:.1f}/100"
            )

            st.progress(int(score))

        st.plotly_chart(
            px.bar(
                pd.DataFrame({
                    "Feature": X.columns,
                    "Importance": model.feature_importances_
                }),
                x="Importance",
                y="Feature",
                orientation="h",
                template="plotly_dark"
            ),
            use_container_width=True
        )

# ==========================================
# ABOUT
# ==========================================

elif page == "About":

    st.subheader("About EduMetric")

    st.write("""
    EduMetric is a B.Tech Data Science project demonstrating:

    - Student performance analytics
    - Data visualization
    - Student record management
    - Machine learning prediction
    - Role-based authentication
    - PDF reporting
    - SQLite user account storage
    """)

    st.markdown("""
    **Required CSV columns:**

    `Attendance_%`, `Study_Hours_Week`,
    `Assignment_Score`, `Final_Marks`

    Optional: `Student_ID`, `Name`, `Department`.
    """)

    st.dataframe(df, use_container_width=True, hide_index=True)

# ==========================================
# STUDENT DASHBOARD
# ==========================================

elif page == "My Student Dashboard":

    sid = user["student_id"]

    student = df[
        df.Student_ID.astype(str) == str(sid)
    ]

    st.subheader("🎓 My Student Dashboard")

    if student.empty:

        st.warning(
            "Your student record is not currently available. Contact the administrator."
        )

    else:

        r = student.iloc[0]

        st.markdown(
            f"### Welcome, {r['Name']}!"
        )

        st.caption(
            f"Student ID: {r.Student_ID} | Department: {r.Department}"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Final Marks",
            f"{r.Final_Marks}/100"
        )

        c2.metric(
            "Attendance",
            f"{r['Attendance_%']}%"
        )

        c3.metric(
            "Performance",
            str(r.Performance_Level)
        )

        st.divider()

        st.subheader("My Performance Analysis")

        chart_data = pd.DataFrame({
            "Metric": [
                "Attendance",
                "Assignment",
                "Final Marks"
            ],
            "Score": [
                r["Attendance_%"],
                r.Assignment_Score,
                r.Final_Marks
            ]
        })

        st.plotly_chart(
            px.bar(
                chart_data,
                x="Metric",
                y="Score",
                color="Metric",
                template="plotly_dark",
                title="My Academic Performance"
            ),
            use_container_width=True
        )

        st.subheader("My Academic Details")

        st.dataframe(
            student[
                [
                    "Student_ID",
                    "Name",
                    "Department",
                    "Attendance_%",
                    "Study_Hours_Week",
                    "Assignment_Score",
                    "Final_Marks",
                    "Performance_Level"
                ]
            ],
            use_container_width=True,
            hide_index=True
        )

        try:
            st.download_button(
                "📄 Download My PDF Report",
                pdf_report(r),
                f"EduMetric_{sid}.pdf",
                "application/pdf"
            )
        except Exception:
            st.warning("PDF generation unavailable.")

# ==========================================
# FOOTER
# ==========================================

st.markdown("---")

st.caption(
    "EduMetric • B.Tech Project • Python | Streamlit | "
    "Pandas | Plotly | Scikit-learn | SQLite"
)
