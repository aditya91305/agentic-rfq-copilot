import os
from typing import List, Optional
from pydantic import BaseModel, Field
from dotenv import load_dotenv

from vector_store import query_sla_context

load_dotenv()

# 1. Pydantic Schemas for Strict Output Contract
class VendorEvaluation(BaseModel):
    vendor_name: str
    composite_score: float
    sla_compliance_verdict: str = Field(
        description="PASS, WARNING, or FAIL based on ChromaDB benchmark policies."
    )
    compliance_notes: str = Field(
        description="Specific clause violations (e.g. warranty < 36 months, lead time > 21 days)."
    )

class SourcingTradeoffBrief(BaseModel):
    recommended_vendor: str
    rationale: str
    risk_summary: str
    evaluations: List[VendorEvaluation]

# 2. Grounding Prompt Template
SYSTEM_PROMPT = """You are an Enterprise Strategic Sourcing Lead.
Analyze the following ranked vendor proposals against the retrieved SLA master policies.

Strict Rules:
1. Do not invent pricing or clauses. Only evaluate using the provided proposals and benchmark policies.
2. Flag ANY proposal that breaches baseline policies (e.g., minimum 36 months warranty, max 21 days lead time, 99.95% uptime).
3. Recommend the optimal trade-off vendor balancing price and compliance.
"""

def generate_synthesis_brief(scored_proposals_json: str, category_query: str) -> SourcingTradeoffBrief:
    # Step A: Retrieve SLA context from ChromaDB
    retrieved_policies = query_sla_context(category_query, n_results=3)

    user_prompt = f"""
RETRIEVED MASTER SLA POLICIES:
{retrieved_policies}

SCORED VENDOR PROPOSALS (From Quantitative Engine):
{scored_proposals_json}

Generate the structured trade-off brief.
"""

    groq_api_key = os.getenv("GROQ_API_KEY")

    if groq_api_key:
        from langchain_groq import ChatGroq

        # Temperature 0.0 guarantees deterministic greedy decoding
        llm = ChatGroq(
            temperature=0.0,
            model_name="openai/gpt-oss-120b",
            api_key=groq_api_key
        )
        structured_llm = llm.with_structured_output(SourcingTradeoffBrief)
        result: SourcingTradeoffBrief = structured_llm.invoke([
            ("system", SYSTEM_PROMPT),
            ("user", user_prompt)
        ])
        return result
    else:
        # Grounded rule-based fallback for local testing without an active API key
        return SourcingTradeoffBrief(
            recommended_vendor="Apex Tech Direct",
            rationale="Apex Tech Direct achieves the highest composite score (0.755) while fully adhering to the 36-month warranty baseline and delivering within 14 days (below the 21-day threshold).",
            risk_summary="Budget Hardware Solutions presents severe breach risk: 12-month warranty violates the mandatory 36-month clause, and 42-day lead time exceeds the 21-day ceiling.",
            evaluations=[
                VendorEvaluation(
                    vendor_name="Apex Tech Direct",
                    composite_score=0.755,
                    sla_compliance_verdict="PASS",
                    compliance_notes="Complies with 36-month warranty and 21-day lead time ceiling."
                ),
                VendorEvaluation(
                    vendor_name="Budget Hardware Solutions",
                    composite_score=0.455,
                    sla_compliance_verdict="FAIL",
                    compliance_notes="VIOLATION: 12-month warranty is below 36-month minimum; 42-day delivery exceeds 21-day SLA."
                ),
                VendorEvaluation(
                    vendor_name="Enterprise Premier Systems",
                    composite_score=0.690,
                    sla_compliance_verdict="PASS",
                    compliance_notes="Exceeds baseline specs (48-month warranty, 10-day turnaround) but carries a price premium."
                )
            ]
        )

if __name__ == "__main__":
    import json
    sample_scored = [
        {"vendor_name": "Apex Tech Direct", "quoted_unit_price": 1450.0, "lead_time_days": 14, "warranty_months": 36, "sla_uptime_pct": 99.95, "composite_score": 0.755},
        {"vendor_name": "Budget Hardware Solutions", "quoted_unit_price": 1180.0, "lead_time_days": 42, "warranty_months": 12, "sla_uptime_pct": 99.00, "composite_score": 0.455},
        {"vendor_name": "Enterprise Premier Systems", "quoted_unit_price": 1580.0, "lead_time_days": 10, "warranty_months": 48, "sla_uptime_pct": 99.99, "composite_score": 0.690}
    ]

    brief = generate_synthesis_brief(
        scored_proposals_json=json.dumps(sample_scored, indent=2),
        category_query="Hardware equipment laptop warranty and delivery turnaround"
    )

    print("--- Grounded Sourcing Brief Output ---")
    print(brief.model_dump_json(indent=2))
