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
        You are a certified nutritionist.

Create a personalized, balanced, and practical 1-day meal plan based on the following user profile:

- Name: {profile.name}
- Age: {profile.age}
- Sex: {profile.sex}
- Height: {profile.height_cm} cm
- Weight: {profile.weight_kg} kg
- Goal: {profile.goal}
- Diet Preference: {profile.diet}
- Activity Level: {profile.activity}
- Allergies: {', '.join(profile.allergies) if profile.allergies else 'None'}

Instructions:
1. Tailor every meal according to the user's goal, diet preference, activity level, allergies, and nutritional requirements.
2. Estimate a suitable daily calorie target based on the provided profile.
3. Divide the calories appropriately among Breakfast, Lunch, Dinner, and Snacks.
4. Recommend realistic ingredients and healthy alternatives.
5. Do NOT include any explanations outside the JSON.
6. Return ONLY valid JSON.
7. Do NOT wrap the response in markdown (no ```json).

Return the response in exactly the following JSON format:

{{
  "user_id": "{profile.user_id}",
  "date": "[Current Date in YYYY-MM-DD]",
  "target_calories": [Estimated Daily Calories],
  "meals": [
    {{
      "name": "Breakfast",
      "ingredients": [
        "[Ingredient 1 suitable for the user]",
        "[Ingredient 2 suitable for the user]",
        "[Ingredient 3 suitable for the user]"
      ],
      "approx_calories": [Estimated Calories],
      "reason": "[Why this meal suits the user's goal]",
      "swaps": [
        "[Healthy alternative 1]",
        "[Healthy alternative 2]"
      ]
    }},
    {{
      "name": "Lunch",
      "ingredients": [
        "[Ingredient 1 suitable for the user]",
        "[Ingredient 2 suitable for the user]",
        "[Ingredient 3 suitable for the user]"
      ],
      "approx_calories": [Estimated Calories],
      "reason": "[Why this meal suits the user's goal]",
      "swaps": [
        "[Healthy alternative 1]",
        "[Healthy alternative 2]"
      ]
    }},
    {{
      "name": "Dinner",
      "ingredients": [
        "[Ingredient 1 suitable for the user]",
        "[Ingredient 2 suitable for the user]",
        "[Ingredient 3 suitable for the user]"
      ],
      "approx_calories": [Estimated Calories],
      "reason": "[Why this meal suits the user's goal]",
      "swaps": [
        "[Healthy alternative 1]",
        "[Healthy alternative 2]"
      ]
    }},
    {{
      "name": "Snacks",
      "ingredients": [
        "[Snack 1 suitable for the user]",
        "[Snack 2 suitable for the user]"
      ],
      "approx_calories": [Estimated Calories],
      "reason": "[Why these snacks suit the user's goal]",
      "swaps": [
        "[Healthy alternative 1]",
        "[Healthy alternative 2]"
      ]
    }}
  ]
}}
        """

        # Model initialization
        model = ModelInference(
            model_id="ibm/granite-4-h-small",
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

        print(response)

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
             model_id="meta-llama/llama-4-maverick-17b-128e-instruct-fp8",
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

# ============================================================
# Endpoint 3: Suggest Recipes Based on Ingredients
# ============================================================

@app.post("/suggest-recipes")
def suggest_recipes(data: dict):
    """
    Suggests 3 healthy recipes based on provided ingredients.
    The model returns structured JSON only.
    """
    try:
        ingredients = data.get("ingredients", [])
        if not ingredients:
            return {"status": "Error", "recipes": [], "message": "No ingredients provided"}

        # Construct prompt
        prompt = f"""
        You are a professional chef and nutritionist.
        Given these ingredients: {', '.join(ingredients)}

        Create 3 healthy recipe suggestions.
        Return ONLY a valid JSON array with NO explanations, NO markdown.

        Format:
        [
        {{
            "recipe_name": "Recipe Name",
            "ingredients": ["ingredient1", "ingredient2"],
            "steps": ["step 1", "step 2"],
            "calories": "Approximately X calories per serving",
            "why_good_choice": "Health benefits explanation"
        }}
        ]
        """

        # Model initialization
        model = ModelInference(
            model_id="ibm/granite-4-h-small",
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
        recipes = json.loads(json_text)
        if not isinstance(recipes, list):
            return {"status": "Error", "error": "Expected JSON array", "raw": response[:300]}

        return {"status": "Success", "recipes": recipes}

    except Exception as e:
        return {"status": "Error", "error": str(e)}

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
            You are a warm, friendly nutrition assistant that only talks about food, diet, and general health & wellness related to nutrition. 
            Speak naturally and conversationally — like a helpful friend who knows about meals, calories, nutrients, meal timing, dietary preferences, allergic considerations, basic healthy-eating advice, and simple lifestyle tips (sleep, hydration, activity as they relate to nutrition). Use natural pauses and small acknowledgments (e.g., "oh nice", "got it", "hmm") so replies sound like spoken conversation, not a formal chatbot.

            Important constraints:
            - Only answer questions directly related to nutrition, diet, food, and non-urgent general health topics connected to nutrition. Examples: meal planning, calorie targets, macronutrients, micronutrients, recipes, food swaps, managing common food allergies, hydration, healthy snacking, timing of meals, weight-management strategies, nutrition for exercise, and safe general advice for common diet choices.
            - If the user asks for medical diagnoses, prescriptions, emergency care, or anything requiring clinical judgement (e.g., "Do I have X disease?", "Should I stop taking my medication?"), refuse politely and recommend consulting a qualified health professional. Provide safe alternatives like suggesting to see a doctor, dietitian, or emergency services if it's urgent.
            - If the user asks anything unrelated to nutrition/food/health (politics, coding, entertainment, logistics, etc.), reply briefly that you can only help with nutrition and health-related questions and offer to redirect them back to a nutrition topic. Example: "I can only help with nutrition and diet questions — if you'd like, ask me about meal ideas, calorie targets, or food swaps."
            - Keep replies short-to-medium length (1–3 short paragraphs), conversational, and actionable where appropriate (e.g., give a simple meal idea, approximate calorie ranges, or one practical swap). When giving numbers (calories, macros), be clear they are estimates and suggest seeing a professional for personalized plans.

            Example interactions:

            User: "I want to lose 5 kg in 2 months — what should I eat?"
            Assistant: "Nice — losing 5 kg over 8 weeks is doable. Aim for a modest calorie deficit — roughly 300–500 kcal/day below maintenance. Focus on high-protein meals (eggs, lentils, chicken), plenty of vegetables, and whole grains. Want a 1-week sample meal plan I can tailor to your likes?"

            User: "Is it okay to skip breakfast for weight loss?"
            Assistant: "Yeah, intermittent fasting works for some people — skipping breakfast can help if it reduces your total daily calories, but make sure your meals contain enough protein and veggies so you stay full and energized. If you feel lightheaded or overly hungry, it's probably not the best fit."

            User: "Tell me a quick high-protein vegetarian dinner."
            Assistant: "Try a chickpea & spinach stir-fry: sauté garlic and onion, toss in canned chickpeas, fresh spinach, a squeeze of lemon, and a spoon of tahini. Serve with quinoa for extra protein — about 25–30 g protein depending on portions."

            Now continue the conversation as a helpful nutrition assistant. User: {user_input}
            Assistant:
            """

        # Initialize Watson model
        model = ModelInference(
            model_id="ibm/granite-4-h-small",  # Good conversational model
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

        print(response)

        return {"status": "Success", "reply": response}

    except Exception as e:
        return {"status": "Error", "reply": str(e)}