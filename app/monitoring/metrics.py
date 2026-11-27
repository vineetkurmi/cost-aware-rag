class Metrics:

    def __init__(self):
        self.total_requests = 0
        self.cache_hits = 0
        self.cache_misses = 0
        self.gemini_calls = 0

        self.total_latency = 0.0

        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self.total_tokens = 0

        self.total_api_cost = 0.0
        self.total_saved_cost = 0.0

        self.small_model_calls = 0
        self.large_model_calls = 0

        self.quality_fallbacks = 0

    def record_request(
        self,
        latency,
        cache_hit,
        input_tokens=0,
        output_tokens=0,
        api_cost=0.0,
        saved_cost=0.0,
        model_type=None,
        quality_fallback=False
    ):
        self.total_requests += 1
        self.total_latency += latency

        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        self.total_tokens += (
            input_tokens + output_tokens
        )

        self.total_api_cost += api_cost
        self.total_saved_cost += saved_cost

        if cache_hit:
            self.cache_hits += 1
        else:
            self.cache_misses += 1
            self.gemini_calls += 1

        if model_type == "small":
            self.small_model_calls += 1
        elif model_type == "large":
            self.large_model_calls += 1

        if quality_fallback:
            self.quality_fallbacks += 1

    def get_metrics(self):

        average_latency = (
            self.total_latency / self.total_requests
            if self.total_requests > 0
            else 0
        )

        hit_rate = (
            self.cache_hits / self.total_requests * 100
            if self.total_requests > 0
            else 0
        )

        return {
            "total_requests": self.total_requests,
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "gemini_calls": self.gemini_calls,
            "cache_hit_rate_percent": round(
                hit_rate,
                2
            ),
            "average_latency_seconds": round(
                average_latency,
                4
            ),
            "total_input_tokens": self.total_input_tokens,
            "total_output_tokens": self.total_output_tokens,
            "total_tokens": self.total_tokens,
            "total_api_cost_usd": round(
                self.total_api_cost,
                8
            ),
            "estimated_saved_cost_usd": round(
                self.total_saved_cost,
                8
            ),
            "small_model_calls": self.small_model_calls,
            "large_model_calls": self.large_model_calls,
            "quality_fallbacks": self.quality_fallbacks
        }