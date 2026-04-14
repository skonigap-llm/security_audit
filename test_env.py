from dotenv import load_dotenv
import os

load_dotenv()

print("OPENAI:", os.getenv("OPENAI_API_KEY"))
print("ANTHROPIC:", os.getenv("ANTHROPIC_API_KEY"))
print("GEMINI:", os.getenv("GEMINI_API_KEY"))