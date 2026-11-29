import os
import chromadb
from chromadb.utils import embedding_functions

# Initialize persistent ChromaDB client
CHROMA_DATA_PATH = "./chroma_db"
client = chromadb.PersistentClient(path=CHROMA_DATA_PATH)

# Use Chroma's lightweight default all-MiniLM-L6-v2 embeddings
embedding_func = embedding_functions.DefaultEmbeddingFunction()

collection = client.get_or_create_collection(
    name="procurement_sla_benchmarks",
    embedding_function=embedding_func
)

# Enterprise baseline clauses that vendors must adhere to
BASELINE_POLICIES = [
    {
        "id": "policy_sla_uptime",
        "category": "Cloud & Infrastructure",
        "text": "Enterprise cloud services and hosted infrastructure must guarantee a minimum uptime of 99.95% monthly. Failure to meet 99.95% incurs a 10% penalty credit; uptime below 99.0% incurs a 25% credit on monthly billing."
    },
    {
        "id": "policy_hardware_warranty",
        "category": "Hardware & Equipment",
        "text": "Enterprise workstation laptops, servers, and network equipment must include a mandatory minimum 36-month on-site next-business-day hardware warranty. Vendor must cover reverse logistics for defective hardware."
    },
    {
        "id": "policy_delivery_lead_time",
        "category": "Supply Chain & Delivery",
        "text": "Standard hardware delivery lead times must not exceed 21 calendar days from Purchase Order issue. Liquidated damages accrue at 1.5% of PO value per week of unexcused delay, capped at 15% total."
    },
    {
        "id": "policy_consulting_sla",
        "category": "Professional Services",
        "text": "Consulting and staff augmentation contracts must include a 14-day defect-rectification period without billable hours. Key personnel turnover requires 30 days prior notice and free onboarding transition."
    },
    {
        "id": "policy_payment_terms",
        "category": "Finance & Terms",
        "text": "Standard enterprise corporate payment terms are Net-60 from invoice date. Early settlement discount of 2% applies if payment is processed within 15 days (2/10 Net-60)."
    }
]

def seed_vector_db():
    # Avoid duplicate additions
    existing_count = collection.count()
    if existing_count > 0:
        print(f"ChromaDB collection already initialized with {existing_count} documents.")
        return

    documents = [p["text"] for p in BASELINE_POLICIES]
    ids = [p["id"] for p in BASELINE_POLICIES]
    metadatas = [{"category": p["category"]} for p in BASELINE_POLICIES]

    collection.add(
        documents=documents,
        ids=ids,
        metadatas=metadatas
    )
    print(f"Successfully indexed {len(documents)} SLA benchmark policies into ChromaDB.")

def query_sla_context(query_str: str, n_results: int = 2) -> str:
    """
    Performs dense semantic retrieval to find relevant SLA clauses.
    """
    results = collection.query(
        query_texts=[query_str],
        n_results=n_results
    )
    retrieved_texts = results["documents"][0]
    return "\n\n".join(retrieved_texts)

if __name__ == "__main__":
    seed_vector_db()
    # Test query
    sample_query = "What is the required laptop warranty and delivery turnaround time?"
    print("\n--- Test Dense Retrieval ---")
    print(f"Query: {sample_query}\n")
    print("Retrieved Context:")
    print(query_sla_context(sample_query))