#!/usr/bin/env python3
"""
Script to list available Gemini models from the API
"""
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Try new package first, fallback to deprecated one for compatibility
try:
    import google.genai as genai
    USE_NEW_API = True
    print("Using new API (google.genai)")
except ImportError:
    try:
        import google.generativeai as genai
        USE_NEW_API = False
        print("Using deprecated API (google.generativeai)")
    except ImportError:
        print("Error: Neither google.genai nor google.generativeai is installed")
        print("Install with: pip install google-generativeai")
        exit(1)

def list_models():
    """List all available models from Gemini API"""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        print("Error: GEMINI_API_KEY environment variable is not set")
        print("Set it in your .env file or export it:")
        print("  export GEMINI_API_KEY=your_api_key_here")
        exit(1)
    
    try:
        if USE_NEW_API:
            # New API (google.genai)
            client = genai.Client(api_key=api_key)
            print("\nListing models using new API...")
            print("=" * 60)
            models = client.models.list()
            for model in models:
                print(f"Model: {model.name}")
                if hasattr(model, 'display_name'):
                    print(f"  Display Name: {model.display_name}")
                if hasattr(model, 'supported_generation_methods'):
                    print(f"  Supported Methods: {model.supported_generation_methods}")
                print()
        else:
            # Deprecated API (google.generativeai)
            genai.configure(api_key=api_key)
            print("\nListing models using deprecated API...")
            print("=" * 60)
            models = genai.list_models()
            
            print(f"\nFound {len(list(models))} models:\n")
            for model in models:
                print(f"Model Name: {model.name}")
                print(f"  Display Name: {model.display_name}")
                print(f"  Supported Methods: {model.supported_generation_methods}")
                if hasattr(model, 'input_token_limit'):
                    print(f"  Input Token Limit: {model.input_token_limit}")
                if hasattr(model, 'output_token_limit'):
                    print(f"  Output Token Limit: {model.output_token_limit}")
                print()
            
            # Also show just the model names for easy copying
            print("\n" + "=" * 60)
            print("Model names (for use in GenerativeModel):")
            print("=" * 60)
            for model in genai.list_models():
                # Extract just the model ID (e.g., "gemini-1.5-flash" from "models/gemini-1.5-flash")
                model_id = model.name.replace('models/', '')
                methods = model.supported_generation_methods
                if 'generateContent' in methods:
                    print(f"  {model_id} (supports generateContent)")
                else:
                    print(f"  {model_id} (does NOT support generateContent)")
                    
    except Exception as e:
        print(f"\nError listing models: {e}")
        print(f"Error type: {type(e).__name__}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    list_models()
