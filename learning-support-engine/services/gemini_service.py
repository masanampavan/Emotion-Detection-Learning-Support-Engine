import os
import logging

import google.generativeai as genai
import streamlit as st
from dotenv import load_dotenv

from services.response_templates import EMOTION_RESPONSES

load_dotenv()

logger = logging.getLogger(__name__)


def _get_api_key():
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        return api_key

    try:
        return st.secrets.get("GEMINI_API_KEY")
    except (FileNotFoundError, KeyError):
        return None


GEMINI_API_KEY = _get_api_key()
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")

def build_prompt(field, problem, emotion, confidence):

    return f"""
You are an AI Learning Support Assistant.

Student Field:
{field}

Problem:
{problem}

Detected Emotion:
{emotion}

Confidence:
{confidence:.2%}

Provide:

1. Acknowledge the student's emotion.
2. Explain the concept clearly.
3. Give 3 practical study tips.
4. End with motivation.

Keep the response friendly and concise.
"""

def get_gemini_response(field, problem, emotion, confidence):

    template = EMOTION_RESPONSES.get(
        emotion.lower(),
        {
            "emoji": "🙂",
            "response": "Keep learning.",
            "action": "Practice regularly."
        }
    )

    if not GEMINI_API_KEY:
        logger.warning("GEMINI_API_KEY is not configured; using a local response.")
        return (
            f"{template['emoji']} {template['response']}\n\n"
            f"Suggestion: {template['action']}"
        )

    try:

        prompt = build_prompt(
            field,
            problem,
            emotion,
            confidence
        )

        response = model.generate_content(
            prompt,
            request_options={"timeout": 8}
        )

        if response.text:
            return response.text.strip()

        logger.warning("Gemini returned an empty response; using a local response.")

    except Exception as error:
        logger.warning(
            "Gemini request failed (%s); using a local response.",
            type(error).__name__
        )

    return (
        f"{template['emoji']} {template['response']}\n\n"
        f"Suggestion: {template['action']}"
    )