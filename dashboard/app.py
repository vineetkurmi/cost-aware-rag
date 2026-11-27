import requests
import streamlit as st


API_BASE_URL = "http://127.0.0.1:8000"


st.set_page_config(
    page_title="Cost-Aware RAG Dashboard",
    page_icon="📊",
    layout="wide"
)


st.title("Cost-Aware RAG Dashboard")
st.caption("Semantic caching, LLM routing, cost, and performance monitoring")


try:
    metrics_response = requests.get(
        f"{API_BASE_URL}/metrics",
        timeout=5
    )
    cost_response = requests.get(
        f"{API_BASE_URL}/cost",
        timeout=5
    )

    metrics_response.raise_for_status()
    cost_response.raise_for_status()

    metrics = metrics_response.json()
    cost = cost_response.json()

except requests.RequestException:
    st.error(
        "Could not connect to the Cost-Aware RAG API. "
        "Make sure FastAPI is running on http://127.0.0.1:8000."
    )
    st.stop()


st.subheader("Request Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Total Requests",
        metrics["total_requests"]
    )

with col2:
    st.metric(
        "Cache Hit Rate",
        f'{metrics["cache_hit_rate_percent"]}%'
    )

with col3:
    st.metric(
        "Cache Hits",
        metrics["cache_hits"]
    )

with col4:
    st.metric(
        "Gemini Calls",
        metrics["gemini_calls"]
    )


st.subheader("Cost Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "API Cost",
        f'${cost["total_api_cost"]:.8f}'
    )

with col2:
    st.metric(
        "Estimated Saved Cost",
        f'${cost["estimated_saved_cost"]:.8f}'
    )

with col3:
    st.metric(
        "Total Tokens",
        metrics["total_tokens"]
    )


st.subheader("Model Usage")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Small Model Calls",
        metrics["small_model_calls"]
    )

with col2:
    st.metric(
        "Large Model Calls",
        metrics["large_model_calls"]
    )


st.subheader("Performance")

col1, col2 = st.columns(2)

with col1:
    st.metric(
        "Average Latency",
        f'{metrics["average_latency_seconds"]:.4f} s'
    )

with col2:
    st.metric(
        "Quality Fallbacks",
        metrics["quality_fallbacks"]
    )


st.subheader("Token Usage")

token_data = {
    "Input Tokens": metrics["total_input_tokens"],
    "Output Tokens": metrics["total_output_tokens"]
}

st.bar_chart(token_data)


st.subheader("Cache Performance")

cache_data = {
    "Cache Hits": metrics["cache_hits"],
    "Cache Misses": metrics["cache_misses"]
}

st.bar_chart(cache_data)


st.caption("Data is fetched live from the Cost-Aware RAG FastAPI service.")