# FastAPI application for Qwen model
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from transformers import AutoProcessor, AutoModelForImageTextToText
from contextlib import asynccontextmanager
import torch

# Global variables to store model and processor
processor = None
model = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for model loading"""
    global processor, model
    
    # Startup
    try:
        print("Loading Qwen3.5-0.8B model...")
        processor = AutoProcessor.from_pretrained("Qwen/Qwen3.5-0.8B")
        model = AutoModelForImageTextToText.from_pretrained("Qwen/Qwen3.5-0.8B")
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Make sure all dependencies are installed: uv sync")
        raise
    
    yield
    
    # Shutdown (cleanup if needed)
    print("Shutting down...")


# Initialize FastAPI app with lifespan
app = FastAPI(
    title="Qwen3.5-0.8B API",
    description="API for asking questions to Qwen3.5-0.8B model",
    version="1.0.0",
    lifespan=lifespan
)


class QuestionRequest(BaseModel):
    question: str


class CodeRequest(BaseModel):
    prompt: str
    language: str = "python"  # Default to Python


class QuestionResponse(BaseModel):
    answer: str


class CodeResponse(BaseModel):
    code: str
    language: str





@app.post("/ask", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """Ask a question to the Qwen model"""
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")
    
    try:
        # Create messages for the model
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": request.question}
                ]
            },
        ]
        
        # Process inputs
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        
        # Generate response
        outputs = model.generate(
            **inputs,
            max_new_tokens=51233,
            temperature=0.7,
            top_p=0.9,
            do_sample=True
        )
        
        # Decode and return the answer
        answer = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:])
        
        return QuestionResponse(answer=answer.strip())
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating response: {str(e)}")


def clean_code_output(text: str, language: str) -> str:
    """Clean up code output to extract only the code"""
    # Remove common prefixes/suffixes
    lines = text.split('\n')
    cleaned_lines = []
    
    # Remove explanation lines (lines that don't look like code)
    for line in lines:
        stripped = line.strip()
        # Skip empty lines at the beginning
        if not stripped and not cleaned_lines:
            continue
        # Skip lines that look like explanations
        if (stripped.startswith(('Here', 'This', 'The', 'To', 'In')) and 
            len(stripped.split()) < 8 and 
            not any(c in stripped for c in ['(', '{', '[', '=', ':'])):
            continue
        # Skip markdown code block markers
        if stripped in ['```', f'```{language}', f'```{language.lower()}']:
            continue
        cleaned_lines.append(line)
    
    # Join and strip
    result = '\n'.join(cleaned_lines).strip()
    
    # Remove trailing explanations
    if '\n\n' in result:
        parts = result.split('\n\n')
        # Take the first part if it looks like code
        if len(parts[0].split('\n')) > 2:  # More than 2 lines
            result = parts[0]
    
    return result


@app.post("/generate-code", response_model=CodeResponse)
async def generate_code(request: CodeRequest):
    """Generate code based on a prompt, returning only the code"""
    if model is None or processor is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet")
    
    try:
        # Create code generation prompt
        code_prompt = f"Write {request.language} code to {request.prompt}. Return only the code without explanations."
        
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": code_prompt}
                ]
            },
        ]
        
        # Process inputs
        inputs = processor.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(model.device)
        
        # Generate code with parameters optimized for code generation
        outputs = model.generate(
            **inputs,
            max_new_tokens=1024,
            temperature=0.5,  # Lower temperature for more precise code
            top_p=0.9,
            do_sample=True
        )
        
        # Decode the response
        raw_response = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:])
        
        # Clean up the response to extract only code
        cleaned_code = clean_code_output(raw_response.strip(), request.language)
        
        return CodeResponse(code=cleaned_code, language=request.language)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating code: {str(e)}")


@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Qwen3.5-0.8B API is running",
        "endpoints": {
            "POST /ask": "Ask a question to the model",
            "POST /generate-code": "Generate code (returns only code without explanations)"
        }
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy" if model is not None else "loading"
    }
