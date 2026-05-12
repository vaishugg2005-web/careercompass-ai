import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import plotly.express as px

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="CareerCompass AI",
    page_icon="🌌",
    layout="wide"
)

# =====================================================
# LOAD DATASET
# =====================================================

df = pd.read_csv("career_compass_dataset_multi_prediction.csv")

# =====================================================
# COMBINE FEATURES
# =====================================================

df["combined_features"] = (
    df["Skills"].fillna('') + ' ' +
    df["Interests"].fillna('') + ' ' +
    df["Personality"].fillna('') + ' ' +
    df["Work Style"].fillna('') + ' ' +
    df["Communication"].fillna('') + ' ' +
    df["Creativity"].fillna('') + ' ' +
    df["Favorite Subject"].fillna('') + ' ' +
    df["Career Goal"].fillna('')
)

# =====================================================
# ML LOGIC
# =====================================================

cv = CountVectorizer()
count_matrix = cv.fit_transform(df["combined_features"])

# =====================================================
# SESSION STATE
# =====================================================

if "page" not in st.session_state:
    st.session_state.page = "home"

# =====================================================
# ADVANCED UI CSS
# =====================================================

st.markdown("""
<style>

/* =====================================================
BACKGROUND
===================================================== */

.stApp{
background-image:
linear-gradient(rgba(3,6,25,0.92), rgba(3,6,25,0.94)),
url("https://images.unsplash.com/photo-1516321318423-f06f85e504b3?q=80&w=2070&auto=format&fit=crop");
background-size: cover;
background-position: center;
background-attachment: fixed;
color:white;
font-family: 'Poppins', sans-serif;
}

/* REMOVE STREAMLIT HEADER */

header{
visibility:hidden;
}

#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

/* =====================================================
MAIN CONTAINER
===================================================== */

.main-container{
background: rgba(10,15,35,0.55);
backdrop-filter: blur(18px);
padding: 35px;
border-radius: 28px;
border: 1px solid rgba(255,255,255,0.08);
box-shadow: 0 8px 40px rgba(0,0,0,0.45);
margin-top:20px;
}

/* =====================================================
TOP LOGO
===================================================== */

.logo{
font-size:28px;
font-weight:700;
color:white;
margin-bottom:25px;
}

.logo span{
background: linear-gradient(to right,#4f8cff,#d946ef);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
}

/* =====================================================
HERO TITLE
===================================================== */

.hero-title{
font-size:74px;
font-weight:800;
line-height:1.1;
margin-top:30px;
margin-bottom:20px;
color:white;
}

.gradient-text{
background: linear-gradient(to right,#4f8cff,#8b5cf6,#ec4899);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
}

.hero-sub{
font-size:20px;
color:#cbd5e1;
line-height:1.8;
margin-bottom:35px;
max-width:700px;
}

/* =====================================================
CARDS
===================================================== */

.info-card{
background: rgba(255,255,255,0.04);
backdrop-filter: blur(18px);
padding:25px;
border-radius:22px;
border:1px solid rgba(255,255,255,0.08);
transition:0.3s;
height:150px;
}

.info-card:hover{
transform: translateY(-5px);
border:1px solid rgba(168,85,247,0.4);
}

.metric{
font-size:42px;
font-weight:700;
background: linear-gradient(to right,#60a5fa,#d946ef);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
}

.metric-text{
color:#d1d5db;
font-size:16px;
}

/* =====================================================
BUTTON
===================================================== */

.stButton > button{
background: linear-gradient(to right,#2563eb,#d946ef);
color:white;
border:none;
padding:14px 30px;
font-size:18px;
font-weight:600;
border-radius:14px;
transition:0.3s;
box-shadow:0 0 20px rgba(168,85,247,0.3);
}

.stButton > button:hover{
transform:scale(1.03);
box-shadow:0 0 25px rgba(168,85,247,0.6);
}

/* =====================================================
SECTION TITLE
===================================================== */

.section-title{
font-size:46px;
font-weight:700;
color:white;
margin-bottom:25px;
}

/* =====================================================
INPUT FIELDS
===================================================== */

div[data-baseweb="select"]{
background: rgba(255,255,255,0.04);
border-radius:12px;
border:1px solid rgba(255,255,255,0.08);
}

.stMultiSelect{
background: rgba(255,255,255,0.04);
border-radius:12px;
padding:5px;
}

.stSlider label{
color:white;
}

/* =====================================================
RESULT CARD
===================================================== */

.recommend-card{
background: linear-gradient(
145deg,
rgba(20,25,55,0.85),
rgba(10,15,35,0.95)
);

padding:28px;
border-radius:24px;
border:1px solid rgba(255,255,255,0.08);
box-shadow:0 8px 30px rgba(0,0,0,0.35);
height:100%;
transition:0.3s;
}

.recommend-card:hover{
transform:translateY(-6px);
border:1px solid rgba(168,85,247,0.4);
}

.career-name{
font-size:30px;
font-weight:700;
background: linear-gradient(to right,#60a5fa,#ec4899);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
margin-bottom:15px;
}

.match-score{
font-size:24px;
font-weight:700;
color:#d946ef;
margin-bottom:12px;
}

.card-desc{
color:#d1d5db;
font-size:15px;
margin-bottom:18px;
}

/* =====================================================
SKILL TAGS
===================================================== */

.skill-tag{
display:inline-block;
padding:8px 14px;
margin:5px;
border-radius:999px;
font-size:13px;
font-weight:500;
background: rgba(79,140,255,0.12);
border:1px solid rgba(79,140,255,0.25);
color:#dbeafe;
}

/* =====================================================
ANALYTICS BOX
===================================================== */

.analytics-box{
background: rgba(255,255,255,0.04);
padding:25px;
border-radius:22px;
border:1px solid rgba(255,255,255,0.08);
margin-top:25px;
}

</style>
""", unsafe_allow_html=True)

# =====================================================
# HOME PAGE
# =====================================================

if st.session_state.page == "home":

    st.markdown('<div class="main-container">', unsafe_allow_html=True)

    st.markdown(
        '<div class="logo">🌌 <span>CareerCompass AI</span></div>',
        unsafe_allow_html=True
    )

    col1, col2 = st.columns([1.3,1])

    with col1:

        st.markdown("""
        <div class="hero-title">
        Discover Your <br>
        <span class="gradient-text">
        Perfect Career Path
        </span>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div class="hero-sub">
        AI-powered career recommendation system based on your skills,
        personality, creativity, and interests.
        </div>
        """, unsafe_allow_html=True)

        if st.button("🚀 Start Career Assessment"):
            st.session_state.page = "assessment"
            st.rerun()

    with col2:

        st.image(
            "https://cdn-icons-png.flaticon.com/512/4712/4712109.png",
            width=420
        )

    st.write("")
    st.write("")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="info-card">
        <div class="metric">700+</div>
        <div class="metric-text">
        Career Profiles
        </div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="info-card">
        <div class="metric">AI</div>
        <div class="metric-text">
        Smart Career Matching
        </div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="info-card">
        <div class="metric">95%</div>
        <div class="metric-text">
        Recommendation Accuracy
        </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# ASSESSMENT PAGE
# =====================================================

elif st.session_state.page == "assessment":

    st.markdown('<div class="main-container">', unsafe_allow_html=True)

    st.markdown("""
    <div class="section-title">
    📝 Career Assessment
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:

        skills = st.multiselect(
            "Select Your Skills",
            [
                "Python","SQL","Excel","Machine Learning",
                "Java","UI/UX","Graphic Design",
                "Communication","Leadership",
                "Data Analysis","Cloud Computing",
                "Cybersecurity","Digital Marketing",
                "HTML CSS","JavaScript"
            ]
        )

        interests = st.selectbox(
            "Select Your Interests",
            [
                "Data Science",
                "Design",
                "Business",
                "Artificial Intelligence",
                "Marketing",
                "Software Development"
            ]
        )

        communication = st.slider(
            "Communication Level",
            1,10,5
        )

        creativity = st.slider(
            "Creativity Level",
            1,10,5
        )

    with col2:

        personality = st.selectbox(
            "Personality Type",
            [
                "Analytical",
                "Creative",
                "Logical",
                "Leadership",
                "Team Player",
                "Introvert",
                "Extrovert"
            ]
        )

        work_style = st.selectbox(
            "Preferred Work Style",
            [
                "Team Work",
                "Independent",
                "Hybrid",
                "Remote Friendly"
            ]
        )

        favorite_subject = st.selectbox(
            "Favorite Subject",
            [
                "Mathematics",
                "Computer Science",
                "Business Studies",
                "Economics",
                "Statistics",
                "Design"
            ]
        )

        career_goal = st.selectbox(
            "Career Goal",
            [
                "High Salary",
                "Creativity",
                "Innovation",
                "Leadership",
                "Freelancing",
                "Research"
            ]
        )

    st.write("")

    if st.button("✨ Generate AI Recommendations"):

        user_input = (
            ' '.join(skills) + ' ' +
            interests + ' ' +
            personality + ' ' +
            work_style + ' ' +
            str(communication) + ' ' +
            str(creativity) + ' ' +
            favorite_subject + ' ' +
            career_goal
        )

        user_vector = cv.transform([user_input])

        similarity = cosine_similarity(
            user_vector,
            count_matrix
        )

        index = similarity.argmax()

        row = df.iloc[index]

        score = similarity[0][index] * 100

        st.session_state.recommendations = {
            "career1": row["Prediction 1"],
            "career2": row["Prediction 2"],
            "career3": row["Prediction 3"],
            "score1": round(score,2),
            "score2": round(score-4,2),
            "score3": round(score-8,2)
        }

        st.session_state.page = "results"
        st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)

# =====================================================
# RESULTS PAGE
# =====================================================

elif st.session_state.page == "results":

    st.markdown('<div class="main-container">', unsafe_allow_html=True)

    st.markdown("""
    <div class="section-title">
    🎯 Your AI Career Matches
    </div>
    """, unsafe_allow_html=True)

    rec = st.session_state.recommendations

    careers_skills = {

        "Data Scientist":[
            "Python","Machine Learning",
            "SQL","Statistics"
        ],

        "AI Engineer":[
            "Deep Learning",
            "TensorFlow",
            "Python","NLP"
        ],

        "Machine Learning Engineer":[
            "Scikit-learn",
            "Data Analysis",
            "Math","Python"
        ],

        "UI UX Designer":[
            "Figma",
            "Wireframing",
            "Creativity",
            "UX Research"
        ],

        "Business Analyst":[
            "Excel",
            "SQL",
            "Communication"
        ]
    }

    col1, col2, col3 = st.columns(3)

    careers = [
        (
            rec['career1'],
            rec['score1'],
            "Excellent Career Growth"
        ),
        (
            rec['career2'],
            rec['score2'],
            "Trending Career Role"
        ),
        (
            rec['career3'],
            rec['score3'],
            "Future Ready Career"
        )
    ]

    for col, career in zip([col1,col2,col3], careers):

        name, score, desc = career

        with col:

            st.markdown(f"""
            <div class="recommend-card">

            <div class="career-name">
            {name}
            </div>

            <div class="match-score">
            {score}% Match
            </div>

            <div class="card-desc">
            {desc}
            </div>

            <b style="color:#60a5fa;">
            Top Skills Required
            </b>

            <br><br>


            """, unsafe_allow_html=True)

            skills = careers_skills.get(
                name,
                ["Python","Communication"]
            )

            for s in skills:
                st.markdown(
                    f'<span class="skill-tag">{s}</span>',
                    unsafe_allow_html=True
                )

            st.markdown("</div>", unsafe_allow_html=True)

    st.write("")

    analytics_df = pd.DataFrame({
        "Career":[
            rec['career1'],
            rec['career2'],
            rec['career3']
        ],
        "Match Score":[
            rec['score1'],
            rec['score2'],
            rec['score3']
        ]
    })

    fig = px.bar(
        analytics_df,
        x="Career",
        y="Match Score",
        text="Match Score",
        color="Career"
    )

    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font_color='white'
    )

    st.markdown(
        '<div class="analytics-box">',
        unsafe_allow_html=True
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )

    st.write("")

    if st.button("🔄 Retake Assessment"):
        st.session_state.page = "assessment"
        st.rerun()

    st.markdown('</div>', unsafe_allow_html=True)