from google import genai
from google.genai import types
import config

client = genai.Client(api_key=config.GEMINI_API_KEY)

def generate_response(prompt, temperature=0.5, max_token=200):
    try:
        client = genai.Client(api_key=config.GEMINI_API_KEY)
        contents = [
            types.Content(role="user", parts=[types.Part.from_text(text=prompt),],),
        ]
        generate_content_config = types.GenerateContentConfig(temperature=temperature, max_output_tokens=max_token, response_mime_type="text/plain")
        response = client.models.generate_content(model="gemini-2.5-flash",
        contents=contents, config=generate_content_config)
        return response.text
    except Exception as e:
        return f"Error generating response: {str(e)}"

