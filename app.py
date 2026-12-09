
import os
import json
import logging
import datetime
from copy import deepcopy

from flask import Flask, request, jsonify
from flask_cors import CORS
from pymongo import MongoClient
from bson import ObjectId
from dotenv import load_dotenv
from google import genai


# ============================================================
# 1. CONFIGURATION
# ============================================================

load_dotenv()

app = Flask(__name__)

app.config["JSON_SORT_KEYS"] = False

logging.basicConfig(level=logging.INFO)

FRONTEND_ORIGIN = os.getenv(
    "FRONTEND_ORIGIN",
    "https://verityai-8c4h.onrender.com/",
)

CORS(
    app,
    resources={
        r"/api/*": {
            "origins": [
                origin.strip()
                for origin in FRONTEND_ORIGIN.split(",")
            ]
        }
    }
)

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not GEMINI_API_KEY:
    raise RuntimeError(
        "GEMINI_API_KEY is missing. Add it to backend/.env"
    )

MODEL = os.getenv(
    "GEMINI_MODEL",
    "gemini-2.5-flash"
)

client = genai.Client(
    api_key=GEMINI_API_KEY
)


# ============================================================
# 2. DATABASE CONFIGURATION
# ============================================================

MONGO_URI = os.getenv(
    "MONGO_URI",
    "mongodb://localhost:27017"
)

MONGO_DB = os.getenv(
    "MONGO_DB",
    "reality_sim"
)

mongo_client = MongoClient(
    MONGO_URI,
    serverSelectionTimeoutMS=3000
)

sims = mongo_client[MONGO_DB].simulations

# In-memory fallback when MongoDB is unavailable.
memory_store = {}


# ============================================================
# 3. SIMULATION CONFIGURATION
# ============================================================

VALID_MODES = [
    "brutal",
    "opportunity",
    "investor"
]

MODE_INSTRUCTIONS = {

    "brutal": """
    MODE: BRUTAL REALITY

    Be a brutally honest but fair startup analyst.

    Challenge weak assumptions.
    Identify reasons the startup could fail.
    Highlight poor unit economics.
    Examine customer acquisition difficulties.
    Do not artificially encourage the founder.

    Give practical recommendations.
    """,

    "opportunity": """
    MODE: OPPORTUNITY

    Identify realistic opportunities in this idea.

    Find underserved customers.
    Identify possible business models.
    Suggest ways to reduce operational complexity.
    Find opportunities for differentiation.

    Do not hide serious risks.
    """,

    "investor": """
    MODE: INVESTOR

    Evaluate this startup as an early-stage investor.

    Examine market potential.
    Evaluate scalability.
    Examine defensibility.
    Evaluate revenue potential.
    Identify funding concerns.
    Examine team and execution requirements.

    Be realistic about investment attractiveness.
    """
}


# ============================================================
# 4. GEMINI JSON RESPONSE STRUCTURE
# ============================================================

SHAPE = """
{
    "viability_score": 0,
    "verdict": "Two plain sentences explaining whether this idea can work and its biggest challenge.",

    "score_breakdown": [
        {
            "category": "Market demand",
            "score": 0,
            "reason": "Explanation"
        }
    ],

    "assumptions": [
        {
            "key": "snake_case_id",
            "label": "Short plain-language assumption",
            "value": "Specific assumed value",
            "importance": "high",
            "status": "untested"
        }
    ],

    "stakeholders": [
        {
            "name": "Small-scale vegetable farmer",
            "role": "Supplier",
            "goal": "Sell more produce",
            "pain_point": "Unpredictable demand"
        }
    ],

    "behaviour": [
        {
            "persona": "Urban working professional",
            "scenario": "What happens during a realistic week",
            "likely_action": "Likely behaviour",
            "adoption_likelihood": 40,
            "objection": "Main reason they might not use the product"
        }
    ],

    "business_risks": [
        {
            "risk": "Platform bypass",
            "severity": 5,
            "why": "Explanation"
        }
    ],

    "technical_risks": [
        {
            "risk": "Inventory synchronization",
            "severity": 4,
            "why": "Explanation"
        }
    ],

    "complexity": {
        "score": 8,
        "mvp_weeks": 16,
        "team_size": 4,
        "breakdown": [
            {
                "area": "Frontend",
                "effort": "medium",
                "note": "Explanation"
            }
        ]
    },

    "failure_scenarios": [
        {
            "title": "The Harvest Ghost Town",
            "trigger": "What triggers the failure",
            "outcome": "What happens next",
            "probability": 70
        }
    ],

    "experiments": [
        {
            "name": "The WhatsApp Farm Box",
            "hypothesis": "What assumption is being tested",
            "method": "How to run it without writing code",
            "cost": "₹2,000",
            "duration": "2 weeks",
            "success_metric": "At least 30% reorder rate"
        }
    ],

    "alternative_models": [
        {
            "name": "Weekly subscription farm boxes",
            "description": "How this model works",
            "advantage": "Why it might work better"
        }
    ],

    "recommendation": "The next practical step for the founder."
}
"""


# ============================================================
# 5. HELPER FUNCTIONS
# ============================================================

def utc_now():
    return datetime.datetime.now(
        datetime.timezone.utc
    ).isoformat()


def valid_object_id(sid):
    return ObjectId.is_valid(sid)


def parse_json_response(response):
    """
    Safely parse Gemini JSON output.
    """

    if not response or not response.text:
        raise ValueError(
            "Gemini returned an empty response."
        )

    text = response.text.strip()

    # Remove accidental Markdown code fences.
    if text.startswith("```"):
        lines = text.splitlines()

        if lines and lines[0].startswith("```"):
            lines = lines[1:]

        if lines and lines[-1].startswith("```"):
            lines = lines[:-1]

        text = "\n".join(lines)

    result = json.loads(text)

    if not isinstance(result, dict):
        raise ValueError(
            "Gemini returned an invalid JSON structure."
        )

    return result


def normalize_result(result):
    """
    Ensure important fields have safe defaults.
    """

    defaults = {
        "viability_score": 0,
        "verdict": "",
        "score_breakdown": [],
        "assumptions": [],
        "stakeholders": [],
        "behaviour": [],
        "business_risks": [],
        "technical_risks": [],
        "complexity": {
            "score": 0,
            "mvp_weeks": 0,
            "team_size": 0,
            "breakdown": []
        },
        "failure_scenarios": [],
        "experiments": [],
        "alternative_models": [],
        "recommendation": ""
    }

    for key, value in defaults.items():
        result.setdefault(key, value)

    try:
        result["viability_score"] = max(
            0,
            min(100, int(result["viability_score"]))
        )
    except (TypeError, ValueError):
        result["viability_score"] = 0

    return result


def safe_insert(document):
    """
    Save a simulation in MongoDB.
    Fall back to memory if MongoDB is unavailable.
    """

    try:
        inserted = sims.insert_one(
            deepcopy(document)
        )

        document["_id"] = inserted.inserted_id

    except Exception:
        app.logger.exception(
            "MongoDB unavailable. Using memory storage."
        )

        document["_id"] = ObjectId()

        memory_store[str(document["_id"])] = deepcopy(
            document
        )

    return document


def get_simulation(sid):
    """
    Find a simulation in MongoDB or memory storage.
    """

    if not valid_object_id(sid):
        return None

    try:
        document = sims.find_one({
            "_id": ObjectId(sid)
        })

        if document:
            return document

    except Exception:
        app.logger.warning(
            "MongoDB lookup failed. Checking memory."
        )

    return memory_store.get(sid)


def format_document(document):
    """
    Convert MongoDB ObjectId to a JSON-compatible ID.
    """

    if not document:
        return None

    result = deepcopy(document)

    result["id"] = str(
        result.pop("_id")
    )

    return result


def save_simulation(
    idea,
    result,
    mode="brutal",
    parent_id=None,
    changed_assumptions=None
):
    document = {
        "idea": idea,
        "mode": mode,
        "result": result,
        "parent_id": parent_id,
        "changed_assumptions": changed_assumptions or [],
        "created": utc_now()
    }

    saved = safe_insert(document)

    return format_document(saved)


# ============================================================
# 6. GEMINI SIMULATION ENGINE
# ============================================================

def simulate(
    idea,
    mode="brutal",
    assumptions=None,
    previous_result=None
):

    if mode not in VALID_MODES:
        mode = "brutal"

    mode_instruction = MODE_INSTRUCTIONS[mode]

    if previous_result and assumptions is not None:

        assumption_instruction = f"""
        The founder has changed assumptions.

        UPDATED ASSUMPTIONS:
        {json.dumps(assumptions, ensure_ascii=False)}

        PREVIOUS SIMULATION:
        {json.dumps(previous_result, ensure_ascii=False)}

        IMPORTANT INSTRUCTIONS:

        1. Treat the supplied assumption values as the founder's
           current scenario inputs, not independently verified facts.

        2. Preserve the same assumption keys wherever possible.

        3. Recalculate the viability score based on the changed
           scenario.

        4. Re-evaluate stakeholders, behaviour, risks, complexity,
           failure scenarios and experiments.

        5. Do not simply copy the previous analysis.

        6. Do not automatically increase the score just because
           assumptions were changed.

        7. Explain the consequences of the new assumptions.

        8. Keep the report specific to the original idea.

        9. If an assumption is unrealistic, explain why.
        """

    elif assumptions is not None:

        assumption_instruction = f"""
        Use these founder-provided assumptions:

        {json.dumps(assumptions, ensure_ascii=False)}

        Re-evaluate the idea using these assumptions.
        """

    else:

        assumption_instruction = """
        Generate 6-8 important assumptions this idea depends on.

        Cover:
        - Customer demand
        - Customer willingness to pay
        - Supply and operations
        - Revenue and unit economics
        - Customer behaviour
        - Technology and execution

        Mark all newly generated assumptions as untested.
        """

    prompt = f"""
    You are RealityLab AI, an experienced startup analyst,
    product strategist and technical architect.

    Your job is to simulate how a startup idea might behave
    in the real world before the founder invests months
    building it.

    Be specific, practical, analytical and honest.

    Do not generate generic startup advice.

    IDEA:
    {idea}

    ANALYSIS MODE:
    {mode.upper()}

    {mode_instruction}

    {assumption_instruction}

    IMPORTANT RULES:

    - Use realistic examples.
    - Use Indian market context when relevant.
    - Express Indian costs in INR (₹).
    - Consider WhatsApp, UPI and Indian customer behaviour
      where relevant.
    - Distinguish assumptions from verified facts.
    - Avoid unsupported certainty.
    - Failure probabilities are subjective scenario estimates,
      not statistically validated predictions.
    - Viability scores are heuristic assessments, not
      scientifically measured probabilities.
    - Give 3-5 specific items in each relevant list.
    - Keep language clear and understandable.

    Return ONLY valid JSON matching this exact structure:

    {SHAPE}
    """

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt,
        config={
            "response_mime_type": "application/json",
            "temperature": 0.7
        }
    )

    result = parse_json_response(response)

    return normalize_result(result)


# ============================================================
# 7. VALIDATION HELPERS
# ============================================================

def read_request():
    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return {}

    return data


def validate_idea(idea):
    if not isinstance(idea, str):
        return False

    idea = idea.strip()

    return 10 <= len(idea) <= 10000


def validate_assumptions(assumptions):
    if not isinstance(assumptions, list):
        return False

    if len(assumptions) > 30:
        return False

    for assumption in assumptions:

        if not isinstance(assumption, dict):
            return False

        key = assumption.get("key")
        value = assumption.get("value")

        if not isinstance(key, str):
            return False

        if not isinstance(value, str):
            return False

        if not key.strip() or len(key) > 100:
            return False

        if len(value) > 1000:
            return False

    return True


def get_mode(data):
    mode = data.get("mode", "brutal")

    if mode not in VALID_MODES:
        return None

    return mode


# ============================================================
# 8. HEALTH CHECK
# ============================================================

@app.get("/api/health")
def health():

    mongo_status = "unknown"

    try:
        mongo_client.admin.command("ping")
        mongo_status = "connected"

    except Exception:
        mongo_status = "unavailable"

    return jsonify({
        "status": "running",
        "application": "RealityLab AI",
        "model": MODEL,
        "database": mongo_status
    })


# ============================================================
# 9. CREATE NEW SIMULATION
# ============================================================

@app.post("/api/simulate")
def new_simulation():

    data = read_request()

    idea = data.get("idea", "").strip()

    if not validate_idea(idea):
        return jsonify({
            "error": "Describe your startup idea in at least 10 characters."
        }), 400

    mode = get_mode(data)

    if not mode:
        return jsonify({
            "error": "Invalid simulation mode."
        }), 400

    try:

        result = simulate(
            idea=idea,
            mode=mode
        )

        saved = save_simulation(
            idea=idea,
            result=result,
            mode=mode
        )

        return jsonify(saved), 201

    except Exception:
        app.logger.exception(
            "New simulation failed."
        )

        return jsonify({
            "error": "Simulation failed. Check your Gemini API configuration and try again."
        }), 502


# ============================================================
# 10. RERUN SIMULATION WITH CHANGED ASSUMPTIONS
# ============================================================

@app.post("/api/simulate/<sid>/rerun")
def rerun_simulation(sid):

    if not valid_object_id(sid):
        return jsonify({
            "error": "Invalid simulation ID."
        }), 400

    parent = get_simulation(sid)

    if not parent:
        return jsonify({
            "error": "Simulation not found."
        }), 404

    data = read_request()

    assumptions = data.get("assumptions")

    if assumptions is None:
        return jsonify({
            "error": "Updated assumptions are required."
        }), 400

    if not validate_assumptions(assumptions):
        return jsonify({
            "error": "Invalid assumptions format."
        }), 400

    mode = get_mode(data) or parent.get("mode", "brutal")

    try:

        previous_result = parent.get(
            "result",
            {}
        )

        result = simulate(
            idea=parent["idea"],
            mode=mode,
            assumptions=assumptions,
            previous_result=previous_result
        )

        previous_score = previous_result.get(
            "viability_score",
            0
        )

        new_score = result.get(
            "viability_score",
            0
        )

        result["comparison"] = {
            "previous_score": previous_score,
            "new_score": new_score,
            "score_change": new_score - previous_score,
            "explanation": (
                "This is an AI-generated scenario comparison. "
                "It is not a statistically validated forecast."
            )
        }

        saved = save_simulation(
            idea=parent["idea"],
            result=result,
            mode=mode,
            parent_id=sid,
            changed_assumptions=assumptions
        )

        return jsonify(saved), 201

    except Exception:
        app.logger.exception(
            "Simulation rerun failed."
        )

        return jsonify({
            "error": "Could not rerun the simulation. Please try again."
        }), 502


# ============================================================
# 11. SIMULATION HISTORY
# ============================================================

@app.get("/api/simulations")
def simulation_history():

    try:

        rows = list(
            sims.find(
                {},
                {
                    "idea": 1,
                    "mode": 1,
                    "created": 1,
                    "parent_id": 1,
                    "result.viability_score": 1
                }
            )
            .sort("created", -1)
            .limit(20)
        )

        return jsonify([
            format_document(row)
            for row in rows
        ])

    except Exception:

        app.logger.warning(
            "MongoDB history unavailable. Returning memory history."
        )

        rows = list(memory_store.values())

        rows.sort(
            key=lambda item: item.get("created", ""),
            reverse=True
        )

        return jsonify([
            format_document(row)
            for row in rows[:20]
        ])


# ============================================================
# 12. GET ONE SIMULATION
# ============================================================

@app.get("/api/simulations/<sid>")
def get_one_simulation(sid):

    if not valid_object_id(sid):
        return jsonify({
            "error": "Invalid simulation ID."
        }), 400

    document = get_simulation(sid)

    if not document:
        return jsonify({
            "error": "Simulation not found."
        }), 404

    return jsonify(
        format_document(document)
    )


# ============================================================
# 13. GET SIMULATION BRANCH / RERUN HISTORY
# ============================================================

@app.get("/api/simulations/<sid>/versions")
def simulation_versions(sid):

    if not valid_object_id(sid):
        return jsonify({
            "error": "Invalid simulation ID."
        }), 400

    try:

        rows = list(
            sims.find({
                "$or": [
                    {"_id": ObjectId(sid)},
                    {"parent_id": sid}
                ]
            }).sort("created", 1)
        )

        return jsonify([
            format_document(row)
            for row in rows
        ])

    except Exception:

        rows = []

        for document in memory_store.values():

            if (
                str(document.get("_id")) == sid
                or document.get("parent_id") == sid
            ):
                rows.append(document)

        rows.sort(
            key=lambda item: item.get("created", "")
        )

        return jsonify([
            format_document(row)
            for row in rows
        ])


# ============================================================
# 14. DELETE SIMULATION
# ============================================================

@app.delete("/api/simulations/<sid>")
def delete_simulation(sid):

    if not valid_object_id(sid):
        return jsonify({
            "error": "Invalid simulation ID."
        }), 400

    deleted = False

    try:

        result = sims.delete_one({
            "_id": ObjectId(sid)
        })

        deleted = result.deleted_count > 0

    except Exception:
        app.logger.warning(
            "MongoDB delete failed. Checking memory storage."
        )

    if sid in memory_store:
        del memory_store[sid]
        deleted = True

    if not deleted:
        return jsonify({
            "error": "Simulation not found."
        }), 404

    return jsonify({
        "message": "Simulation deleted successfully."
    })


# ============================================================
# 15. GLOBAL ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def not_found(error):

    return jsonify({
        "error": "API endpoint not found."
    }), 404


@app.errorhandler(405)
def method_not_allowed(error):

    return jsonify({
        "error": "HTTP method not allowed."
    }), 405


@app.errorhandler(500)
def internal_error(error):

    app.logger.exception(
        "Unexpected server error."
    )

    return jsonify({
        "error": "Internal server error."
    }), 500

@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "RealityLab AI Backend"
    }), 200
# ============================================================
# 16. START SERVER
# ============================================================

if __name__ == "__main__":

    PORT = int(
        os.getenv("PORT", 5000)
    )

    DEBUG = (
        os.getenv("FLASK_DEBUG", "false").lower()
        == "true"
    )

    print("\n===================================")
    print("       REALITYLAB AI BACKEND")
    print("===================================")
    print(f"Model: {MODEL}")
    print(f"Port: {PORT}")
    print(f"Frontend: {FRONTEND_ORIGIN}")
    print("===================================\n")

    app.run(
        host="0.0.0.0",
        port=PORT,
        debug=DEBUG,
        use_reloader=False
    )
