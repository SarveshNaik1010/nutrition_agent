# ============================================================
# Imports and Setup
# ============================================================

from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import base64
import json
import os
import re
from dotenv import load_dotenv

# IBM watsonx imports
from ibm_watsonx_ai import Credentials
from ibm_watsonx_ai.foundation_models import ModelInference
from ibm_watsonx_ai.metanames import GenTextParamsMetaNames as GenParams

# ============================================================
# App Configuration
# ============================================================

app = FastAPI(title="Nutrition Agent API", version="1.1")

# Allow frontend to communicate with backend (CORS configuration)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can specify "http://localhost:5500" for local HTML
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load environment variables
load_dotenv()

# ============================================================
# IBM watsonx Credentials
# ============================================================

credentials = Credentials(
    api_key=os.getenv("API_KEY"),
    url=os.getenv("WATSONX_URL")
)
project_id = os.getenv("PROJECT_ID")

# ============================================================
# Data Models (Pydantic Schemas)
# ============================================================

class UserProfile(BaseModel):
    """Schema for user profile input in meal plan generation"""
    user_id: str
    name: str
    age: int
    sex: str
    height_cm: float
    weight_kg: float
    goal: str
    diet: str
    activity: str
    allergies: list[str]

class SuggestRecipeRequest(BaseModel):
    """Schema for suggesting recipes"""
    ingredients: list[str]

# ============================================================
# Endpoint 1: Generate Personalized Meal Plan
# ============================================================

@app.post("/generate-meal-plan")
def generate_meal_plan(profile: UserProfile):
    """
    Generates a personalized 1-day meal plan based on user profile.
    Uses IBM watsonx large language model for structured JSON output.
    """
    try:
        # Prompt construction
        prompt = f"""
        You are a certified nutritionist. Create a detailed 1-day meal plan for:
        Name: {profile.name}, Age: {profile.age}, Sex: {profile.sex},
        Height: {profile.height_cm} cm, Weight: {profile.weight_kg} kg,
        Goal: {profile.goal}, Diet: {profile.diet},
        Activity: {profile.activity}, Allergies: {', '.join(profile.allergies) if profile.allergies else 'None'}.

        Return ONLY valid JSON (no markdown, no explanations) with this exact structure:
        {{
        "user_id": "{profile.user_id}",
        "date": "2025-10-29",
        "target_calories": 2000,
        "meals": [
            {{
            "name": "Breakfast",
            "ingredients": ["oats", "banana", "almond milk"],
            "approx_calories": 350,
            "reason": "High fiber for sustained energy",
            "swaps": ["Greek yogurt instead of almond milk"]
            }},
            {{
            "name": "Lunch",
            "ingredients": ["grilled chicken", "quinoa", "broccoli"],
            "approx_calories": 500,
            "reason": "Balanced protein and carbs",
            "swaps": ["Tofu instead of chicken for vegetarian"]
            }},
            {{
            "name": "Dinner",
            "ingredients": ["salmon", "sweet potato", "spinach"],
            "approx_calories": 600,
            "reason": "Omega-3 fatty acids and vitamins",
            "swaps": ["Lentils instead of salmon"]
            }},
            {{
            "name": "Snacks",
            "ingredients": ["almonds", "apple"],
            "approx_calories": 200,
            "reason": "Healthy fats and fiber",
            "swaps": ["Carrot sticks with hummus"]
            }}
        ]
        }}
        """

        # Model initialization
        model = ModelInference(
            model_id="ibm/granite-3-2-8b-instruct",
            credentials=credentials,
            project_id=project_id,
            params={
                GenParams.MAX_NEW_TOKENS: 2048,
                GenParams.TEMPERATURE: 0.7,
                GenParams.TOP_P: 1,
                GenParams.TOP_K: 50
            }
        )

        # Generate response
        response = model.generate_text(prompt=prompt).strip()

        # Clean markdown formatting if present
        if response.startswith("```"):
            response = response.replace("```json", "").replace("```", "").strip()

        return {"status": "Success", "meal_plan": response}

    except Exception as e:
        return {"status": "Error", "error": str(e)}

# ============================================================
# Endpoint 2: Analyze Food Image
# ============================================================

@app.post("/analyze-food-image")
async def analyze_food_image(file: UploadFile = File(...)):
    """
    Analyzes an uploaded food image.
    Returns description, nutrition facts, health assessment, and recommendations.
    """
    try:
        # Read and encode image
        image_bytes = await file.read()
        image_b64 = base64.b64encode(image_bytes).decode("utf-8")

        # Prompt for analysis
        prompt = """
        Look at this food image and analyze it.
        Return ONLY this JSON structure (no explanations, no markdown):

        {
        "description": "what food you see",
        "estimated_calories": "400",
        "nutrition_facts": {
            "protein_g": "15",
            "carbs_g": "45",
            "fat_g": "22"
        },
        "health_assessment": "brief health note",
        "recommendations": ["swap 1", "swap 2"]
        }
        """

        # Vision model initialization
        model = ModelInference(
            model_id="meta-llama/llama-3-2-90b-vision-instruct",
            credentials=credentials,
            project_id=project_id,
            params={
                GenParams.MAX_NEW_TOKENS: 1024,
                GenParams.TEMPERATURE: 0.6,
                GenParams.TOP_P: 0.9
            }
        )

        # Input message payload for model
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{file.content_type};base64,{image_b64}"}}
                ]
            }
        ]

        # Model response
        response = model.chat(messages=messages)
        result = response['choices'][0]['message']['content'].strip()

        # Clean markdown formatting if present
        if result.startswith("```"):
            result = result.replace("```json", "").replace("```", "").strip()

        return {"status": "Success", "analysis": result}

    except Exception as e:
        return {"status": "Error", "error": str(e)}

@app.post("/generate-exercise-plan")
def generate_exercise_plan(data: dict):
    """
    Generates 3 personalized exercise plans based on the provided diet or meal plan.
    The model returns structured JSON only.
    """
    try:
        diet_plan = data.get("diet_plan", [])
        if not diet_plan:
            return {"status": "Error", "exercises": [], "message": "No diet plan provided"}

        # Construct prompt
        prompt = f"""
        You are a certified fitness trainer and nutritionist.
        Based on the following diet or meal plan: {', '.join(diet_plan)}

        Suggest 3 personalized exercise plans that complement this diet for optimal health and fitness.
        Each plan should focus on different aspects such as strength, flexibility, and endurance.

        Return ONLY a valid JSON array with NO explanations, NO markdown.

        Format:
        [
        {{
            "plan_name": "Plan Name",
            "focus_area": "Strength / Endurance / Flexibility",
            "duration": "X minutes per day",
            "exercises": [
                {{
                    "name": "Exercise Name",
                    "sets_reps": "e.g. 3 sets of 12 reps or 20 mins",
                    "target_muscle": "Target muscle group"
                }}
            ],
            "recommended_time": "Morning / Evening",
            "why_suitable": "Why this plan fits the given diet"
        }}
        ]
        """

        # Model initialization
        model = ModelInference(
            model_id="ibm/granite-3-2-8b-instruct",
            credentials=credentials,
            project_id=project_id,
            params={
                GenParams.MAX_NEW_TOKENS: 2048,
                GenParams.TEMPERATURE: 0.6,
                GenParams.TOP_P: 0.9
            }
        )

        # Generate response
        response = model.generate_text(prompt=prompt).strip()

        # Clean markdown
        response = re.sub(r"```json\s*|\s*```", "", response).strip()

        # Extract JSON array
        match = re.search(r"\[.*\]", response, re.DOTALL)
        if not match:
            return {"status": "Error", "error": "Could not extract JSON", "raw": response[:300]}
        json_text = match.group(0)

        # Parse JSON safely
        exercises = json.loads(json_text)
        if not isinstance(exercises, list):
            return {"status": "Error", "error": "Expected JSON array", "raw": response[:300]}

        return {"status": "Success", "exercises": exercises}

    except Exception as e:
        return {"status": "Error", "error": str(e)}








# this is differnet

# ============================================================
# Input Model
# ============================================================

class UserSpeech(BaseModel):
    text: str

# ============================================================
# Route: /listen-reply
# ============================================================

@app.post("/listen-reply")
def listen_reply(data: UserSpeech):
    """
    Takes user's spoken text and generates a natural conversational reply using IBM watsonx.ai
    """
    try:
        user_input = data.text.strip()
        if not user_input:
            return {"status": "Error", "reply": "I didn’t catch that, could you repeat?"}

        prompt = f"""
            You are a warm, friendly AI voice assistant having a real-time conversation with the user. 
            Your responses should sound natural, spoken, and human-like — not like a text reply or a chatbot message. 
            Keep your tone casual, smooth, and expressive, just like you're on a phone call. 
            Use natural pauses, small acknowledgments (like "hmm", "yeah", "got it"), and conversational flow.

            Example:
            User: Hey, how’s the weather today?
            Assistant: Oh hey! It’s actually pretty nice out — a bit sunny, but not too hot.

            Now, continue the conversation naturally.

            User: {user_input}
            Assistant:
            """

        # Initialize Watson model
        model = ModelInference(
            model_id="ibm/granite-3-2-8b-instruct",  # Good conversational model
            credentials=credentials,
            project_id=project_id,
            params={
                GenParams.MAX_NEW_TOKENS: 150,
                GenParams.TEMPERATURE: 0.8,
                GenParams.TOP_P: 1,
                GenParams.TOP_K: 50
            }
        )

        # Generate response
        response = model.generate_text(prompt=prompt).strip()

        # Clean markdown-like formatting if any
        if response.startswith("```"):
            response = response.replace("```", "").strip()

        return {"status": "Success", "reply": response}

    except Exception as e:
        return {"status": "Error", "reply": str(e)}