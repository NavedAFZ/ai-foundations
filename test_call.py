import os
import time
from dotenv import load_dotenv
from google import genai

# 1. Load GEMINI_API_KEY from the .env file
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found! Check your .env file.")

# 2. Initialize the official Gemini client
client = genai.Client(api_key=api_key)

# 3. Send a test prompt and measure latency + token usage
start_time = time.time()
response = client.models.generate_content(
   model="gemini-3.5-flash-lite",
    contents="Explain tokenization to a senior Ruby on Rails engineer in 3 bullet points.",
)
elapsed = time.time() - start_time

# 4. Print the response and metadata
print("\n--- MODEL RESPONSE ---")
print(response.text)
print("\n--- METRICS ---")
print(f"Latency: {elapsed:.2f} seconds")
print(f"Input tokens: {response.usage_metadata.prompt_token_count}")
print(f"Output tokens: {response.usage_metadata.candidates_token_count}")
print(f"Total tokens: {response.usage_metadata.total_token_count}")