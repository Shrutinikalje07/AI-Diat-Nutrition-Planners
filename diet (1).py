# --------------------------- diet_app.py ---------------------------
import os
import streamlit as st
from dotenv import load_dotenv
from groq import Groq
from crewai import Agent, Task, Crew

# Load .env properly
load_dotenv(dotenv_path=".env")

# --------------------------- GROQ KEY ---------------------------
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# Debug: Show first 5 chars (optional)
st.write("🔑 Groq Key Loaded:", (GROQ_API_KEY[:5] + "****") if GROQ_API_KEY else "❌ Not Loaded")

# --------------------------- CUSTOM LLM (Groq Only) ---------------------------
class GroqLLM:
    model_name = "groq"
    provider = "groq"

    def __init__(self, model="llama-3.1-8b-instant", temperature=0.4, max_tokens=700):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("❌ ERROR: GROQ_API_KEY not found in environment!")

        self.client = Groq(api_key=api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def call(self, messages, **kwargs):
        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens
        )

        return response.choices[0].message["content"]

    def supports_stop_words(self): return True
    def supports_streaming(self): return False
    def supports_system_messages(self): return True
    def supports_multiple_messages(self): return True


# ---- Prevent CrewAI from using OPENAI provider ----
import crewai.agent.core as core
core.create_llm = lambda x: x

# --------------------------- AGENTS ---------------------------
diet_analyzer = Agent(
    role="Health Analyzer",
    goal="Analyze user's body metrics.",
    backstory="You are a certified diet specialist.",
    llm=GroqLLM(),
    allow_delegation=False
)

diet_planner = Agent(
    role="Diet Planner",
    goal="Build an ideal diet plan.",
    backstory="You are an expert nutritionist.",
    llm=GroqLLM(),
    allow_delegation=False
)

# --------------------------- STREAMLIT UI ---------------------------
st.title("🥗 AI Diet Nutrition Planner")

age = st.number_input("Age", 10, 100, 22)
gender = st.selectbox("Gender", ["Female", "Male"])
weight = st.number_input("Weight (kg)", 20, 200, 55)
height = st.number_input("Height (cm)", 120, 220, 160)
activity = st.selectbox("Activity Level", ["Low", "Moderate", "High"])
goal = st.selectbox("Goal", ["Weight Loss", "Weight Gain", "Maintain"])
meal_style = st.selectbox("Meal Style", ["Indian", "Western", "Mixed"])
food_type = st.selectbox("Food Preference", ["Vegetarian", "Non-Vegetarian"])
health_issues = st.text_area("Health Issues (optional)")

user_data = f"""
Age: {age}
Gender: {gender}
Weight: {weight}
Height: {height}
Activity: {activity}
Goal: {goal}
Meal Style: {meal_style}
Food: {food_type}
Health Issues: {health_issues}
"""

if st.button("Generate Diet Plan"):

    if not GROQ_API_KEY:
        st.error("❌ Missing GROQ_API_KEY. Add a valid key in your .env file.")
        st.stop()

    try:
        # ----- TASKS -----
        t1 = Task(
            description=f"Analyze this user's health:\n{user_data}",
            expected_output="Health Analysis",
            agent=diet_analyzer
        )

        t2 = Task(
            description="Create a complete, detailed day diet plan based on analysis.",
            expected_output="Diet Plan",
            agent=diet_planner
        )

        # ----- CREW -----
        crew = Crew(
            agents=[diet_analyzer, diet_planner],
            tasks=[t1, t2]
        )

        result = crew.kickoff()

        # ----- OUTPUT -----
        st.subheader("🩺 Health Analysis")
        st.write(result.tasks_output[0].raw)

        st.subheader("🍽️ Diet Plan")
        st.write(result.tasks_output[1].raw)

    except Exception as e:
        st.error(f"❌ Error: {str(e)}")
