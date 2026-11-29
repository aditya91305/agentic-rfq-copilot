from typing import List, Optional, Dict
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from scoring_engine import compute_vendor_tradeoffs, DEFAULT_WEIGHTS
from llm_agent import generate_synthesis_brief, SourcingTradeoffBrief

app = FastAPI(
    title="Agentic Sourcing & RFQ Analysis Co-Pilot API",
    description="Enterprise Decision Synthesis Service: Combines MCDA multi-criteria scoring with vector-grounded LLM synthesis.",
    version="1.0.0"
)

# 1. API Request Models
class VendorQuote(BaseModel):
    vendor_name: str
    quoted_unit_price: float = Field(gt=0, description="Price per unit in USD")
    lead_time_days: int = Field(gt=0, description="Delivery turnaround in calendar days")
    warranty_months: int = Field(ge=0, description="Hardware warranty length in months")
    sla_uptime_pct: float = Field(ge=0.0, le=100.0, description="Guaranteed uptime percentage")

class RFQAnalysisRequest(BaseModel):
    category_query: str = Field(
        ..., 
        example="Enterprise workstation laptop warranty, delivery turnaround, and SLA baseline"
    )
    proposals: List[VendorQuote]
    weights: Optional[Dict[str, float]] = None

# 2. API Response Model
class QuantitativeRanking(BaseModel):
    rank: int
    vendor_name: str
    quoted_unit_price: float
    composite_score: float
    risk_score: float

class RFQAnalysisResponse(BaseModel):
    quantitative_rankings: List[QuantitativeRanking]
    synthesis_brief: SourcingTradeoffBrief

@app.get("/health")
def health_check():
    return {"status": "healthy", "service": "rfq-analysis-copilot"}

@app.post("/api/v1/analyze-rfq", response_model=RFQAnalysisResponse)
def analyze_rfq(request: RFQAnalysisRequest):
    if len(request.proposals) < 2:
        raise HTTPException(
            status_code=400, 
            detail="At least 2 vendor proposals are required for comparative trade-off analysis."
        )

    try:
        # Step A: Convert Pydantic models to dicts for Pandas MCDA engine
        proposals_raw = [p.model_dump() for p in request.proposals]
        
        # Step B: Compute Multi-Criteria Decision Analysis (MCDA) in Pandas
        scored_df = compute_vendor_tradeoffs(proposals_raw, weights=request.weights)
        
        # Step C: Extract structured quantitative summary
        rankings = []
        for _, row in scored_df.iterrows():
            rankings.append(
                QuantitativeRanking(
                    rank=int(row["rank"]),
                    vendor_name=str(row["vendor_name"]),
                    quoted_unit_price=float(row["quoted_unit_price"]),
                    composite_score=float(row["composite_score"]),
                    risk_score=float(row["risk_score"])
                )
            )

        # Step D: LLM Synthesis with ChromaDB SLA Grounding
        scored_json = scored_df.to_json(orient="records")
        synthesis = generate_synthesis_brief(
            scored_proposals_json=scored_json,
            category_query=request.category_query
        )

        return RFQAnalysisResponse(
            quantitative_rankings=rankings,
            synthesis_brief=synthesis
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Pipeline execution failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)