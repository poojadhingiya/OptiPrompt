from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from db import init_db, add_prompt_pair, get_similar_prompts, save_to_history
from llm import optimize_prompt, evaluate_optimization

app = FastAPI(title="OptiPrompt API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PromptRequest(BaseModel):
    user_prompt: str

@app.on_event("startup")
def startup_event():
    init_db()

@app.post("/optimize")
async def optimize(req: PromptRequest):
    try:
        similar_pairs = get_similar_prompts(req.user_prompt)
        optimized_prompt = optimize_prompt(req.user_prompt, similar_pairs)
        metrics = evaluate_optimization(req.user_prompt, optimized_prompt)
        
        return {
            "original_prompt": req.user_prompt,
            "optimized_prompt": optimized_prompt,
            "metrics": metrics,
            "similar_retrieved": similar_pairs
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/compare")
async def compare(req: PromptRequest):
    """
    Comparison with Baseline
    """
    try:
        # 1. Base Logic (Real AI call but NO optimization)
        # This shows what a standard LLM gives you for a 'bad' prompt
        from llm import _get_llm_client
        client = _get_llm_client()
        base_response = "API Key required for real baseline comparison."
        
        if client:
            # Baseline: Basic enhancement without expert rules
            base_comp = client.chat.completions.create(
                model="llama-3.3-70b-versatile",
                messages=[{"role": "user", "content": f"Enhance this prompt for better results: {req.user_prompt}"}],
                max_tokens=200
            )
            base_response = base_comp.choices[0].message.content.strip()
        
        # 2. Optimized Logic (Your Solution)
        similar_pairs = get_similar_prompts(req.user_prompt)
        optimized_prompt = optimize_prompt(req.user_prompt, similar_pairs)
        
        # 3. Calculate Metrics for BOTH
        base_metrics = evaluate_optimization(req.user_prompt, base_response)
        opti_metrics = evaluate_optimization(req.user_prompt, optimized_prompt)
        
        # 4. Save to SQL History (Requirement iv)
        save_to_history(req.user_prompt, optimized_prompt, opti_metrics['bleu'])
        
        return {
            "base": base_response,
            "optimized": optimized_prompt,
            "base_metrics": base_metrics,
            "opti_metrics": opti_metrics,
            "rag_used": len(similar_pairs) > 0
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
def health():
    return {"status": "ok"}
