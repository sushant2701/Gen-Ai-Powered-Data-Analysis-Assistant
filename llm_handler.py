import os
import re
from google import genai
from google.genai import types
from dotenv import load_dotenv
import pandas as pd
from data_profiler import get_schema_summary

# Load environment variables using absolute path relative to this module
current_dir = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(current_dir, ".env")
load_dotenv(env_path, override=True)

def get_gemini_client() -> genai.Client:
    """
    Initializes and returns the Google GenAI client.
    Supports standard dotenv variables, extracting keys from pasted cURL scripts,
    reading raw .env files directly if the syntax was malformed, and matching
    modern GCP headers (X-goog-api-key).
    """
    api_key = None
    
    # 1. Try to manually parse the .env file first to support raw curl/URL pastes
    current_dir = os.path.dirname(os.path.abspath(__file__))
    env_file_path = os.path.join(current_dir, ".env")
    
    try:
        if os.path.exists(env_file_path):
            with open(env_file_path, "r", encoding="utf-8") as f:
                file_content = f.read()
            
            # Search for header parameter in pasted curl
            match_h = re.search(r"X-goog-api-key:\s*['\"]?([A-Za-z0-9_\.-]+)['\"]?", file_content, re.IGNORECASE)
            if match_h:
                api_key = match_h.group(1)
            else:
                # Search for key=URL pattern
                match_u = re.search(r"key=([A-Za-z0-9_\.-]+)", file_content)
                if match_u:
                    api_key = match_u.group(1)
                else:
                    # Match direct assignment line by line
                    for line in file_content.splitlines():
                        if line.strip().startswith("GEMINI_API_KEY="):
                            api_key = line.split("=", 1)[1].strip().strip("'\"")
                            break
    except Exception:
        pass

    # 2. Fall back to standard environment variables if not found in .env
    if not api_key:
        api_key = os.getenv("GEMINI_API_KEY")

    if not api_key or api_key == "your_gemini_api_key_here":
        raise ValueError(
            "Gemini API key is not configured. Please add a valid GEMINI_API_KEY "
            "to your .env file or environment variables."
        )
        
    # Standard cleanup of the loaded key string (in case the loaded string is a curl line)
    api_key_clean = api_key.strip()
    
    # Extract from header format if present inside the key variable
    match_header = re.search(r"X-goog-api-key:\s*['\"]?([A-Za-z0-9_\.-]+)['\"]?", api_key_clean, re.IGNORECASE)
    if match_header:
        api_key_clean = match_header.group(1)
    else:
        # Extract from URL param
        match_url = re.search(r"key=([A-Za-z0-9_\.-]+)", api_key_clean)
        if match_url:
            api_key_clean = match_url.group(1)
        else:
            # Extract anything looking like a valid Gemini Key (AQ. or AIzaSy)
            match_any = re.search(r"\b((?:AIzaSy|AQ)[A-Za-z0-9_\.-]{10,})\b", api_key_clean)
            if match_any:
                api_key_clean = match_any.group(1)
                
    return genai.Client(api_key=api_key_clean)

def clean_generated_code(raw_code: str) -> str:
    """
    Cleans up the LLM generated response by stripping code markdown blocks,
    system/conversational fillers, or accidental import redundancies.
    """
    if not raw_code:
        return ""
        
    cleaned = raw_code.strip()
    
    # 1. Remove standard markdown code wrappers (e.g., ```python ... ``` or ``` ...)
    pattern = r"^```(?:python)?\n?(.*?)\n?```$"
    match = re.search(pattern, cleaned, re.DOTALL | re.IGNORECASE)
    if match:
        cleaned = match.group(1).strip()
    else:
        # Fallback: remove any starting or ending backticks
        cleaned = re.sub(r"^```(python)?", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"```$", "", cleaned)
        cleaned = cleaned.strip()
        
    # 2. Filter out single line/inline backticks if present
    cleaned = cleaned.strip("` ")
    
    # 3. Security sanitization: Filter out dangerous command line or OS injection keywords
    # to safeguard against malicious code injection.
    dangerous_keywords = [
        "__import__", "subprocess", "os.system", "os.popen", "shutil", 
        "os.rmdir", "os.remove", "os.unlink", "eval(", "exec(", 
        "open(", "sys.exit", "sh ", "bash "
    ]
    for keyword in dangerous_keywords:
        if keyword in cleaned:
            raise PermissionError(
                f"Security check failed: Generated code contains unauthorized command/system call '{keyword}'."
            )
            
    return cleaned

def generate_pandas_code(query: str, df: pd.DataFrame) -> str:
    """
    Given a user natural language query and a DataFrame:
    1. Extracts the schema dynamically.
    2. Builds the system instructions and user query prompt.
    3. Invokes the Gemini API (gemini-2.5-flash) using google-genai SDK.
    4. Cleans and returns execution-ready Pandas code.
    """
    client = get_gemini_client()
    
    # Extract schema details
    schema_info = get_schema_summary(df)
    
    # Strict instructions focusing on direct execution and visualization integration.
    system_instruction = (
        "You are an expert Python and Pandas code generator designed for a Generative AI-powered Data Analysis Assistant.\n"
        "Given a local Pandas DataFrame named 'df' and its schema, generate the exact, executable Python/Pandas script to answer the query.\n\n"
        "STRICT CONSTRAINTS:\n"
        "1. Output ONLY executable Python code. Do not include markdown code block wrappers (like ```python) in your system instructions, and do NOT include conversational explanations, comments, or intro/outro text.\n"
        "2. The code MUST operate directly on the local DataFrame named 'df'. Do NOT load or recreate the dataframe, and do NOT use dummy data.\n"
        "3. Keep the code safe, secure, and clean. Never import dangerous modules (like os, sys, subprocess, shutil).\n"
        "4. Output styling rules:\n"
        "   - If the user wants a visualization (chart, graph, plot), build the plot using Matplotlib or Seaborn, and render it. "
        "We support standard streamlit. "
        "Save or construct the figure inside a variable called `fig`. Always initialize the figure with: `fig, ax = plt.subplots(figsize=(10, 6))`.\n"
        "   - If the user query is purely analytical (returns a dataframe, series, scalar, or statistical description), "
        "assign the final result to a variable named `result`. If the query returns a dataframe or table, store it in `result` so the application can render it beautifully.\n"
        "   - To print intermediate values, use `print()`: the application will capture standard output and display it to the user.\n"
    )
    
    prompt = (
        f"--- DATA SCHEMAS & PREVIEW ---\n"
        f"{schema_info}\n\n"
        f"--- USER REQUEST ---\n"
        f"Query: \"{query}\"\n\n"
        f"Generate the exact Python code utilizing 'df' now:"
    )
    
    # Invoke Gemini API
    response = client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=0.1,  # Low temperature for highly structured and precise code generation
        )
    )
    
    raw_code = response.text
    cleaned_code = clean_generated_code(raw_code)
    
    return cleaned_code
