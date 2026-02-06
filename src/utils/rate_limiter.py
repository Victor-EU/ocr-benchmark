"""Token bucket rate limiting for API calls."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import Dict, Optional

import structlog

logger = structlog.get_logger()


@dataclass
class TokenBucket:
    """Token bucket for rate limiting."""
    capacity: float  # Maximum tokens
    tokens: float  # Current tokens
    refill_rate: float  # Tokens per second
    last_refill: float  # Timestamp of last refill

    def __init__(self, rate_per_minute: float):
        """
        Initialize token bucket.

        Args:
            rate_per_minute: Maximum requests per minute
        """
        self.capacity = rate_per_minute
        self.tokens = rate_per_minute
        self.refill_rate = rate_per_minute / 60.0  # tokens per second
        self.last_refill = time.monotonic()

    def _refill(self) -> None:
        """Refill tokens based on elapsed time."""
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.capacity, self.tokens + elapsed * self.refill_rate)
        self.last_refill = now

    def try_acquire(self, tokens: float = 1.0) -> bool:
        """Try to acquire tokens without blocking."""
        self._refill()
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True
        return False

    def wait_time(self, tokens: float = 1.0) -> float:
        """Calculate wait time needed to acquire tokens."""
        self._refill()
        if self.tokens >= tokens:
            return 0.0
        needed = tokens - self.tokens
        return needed / self.refill_rate


class TokenBucketRateLimiter:
    """Rate limiter using token bucket algorithm."""

    def __init__(
        self,
        rpm: Optional[int] = None,  # Requests per minute
        tpm: Optional[int] = None,  # Tokens per minute (for LLM APIs)
    ):
        """
        Initialize rate limiter.

        Args:
            rpm: Requests per minute limit
            tpm: Tokens per minute limit (for APIs that count tokens)
        """
        self.rpm_bucket = TokenBucket(rpm) if rpm else None
        self.tpm_bucket = TokenBucket(tpm) if tpm else None
        self._lock = asyncio.Lock()

    async def acquire(self, tokens: int = 0) -> None:
        """
        Acquire rate limit permission, waiting if necessary.

        Args:
            tokens: Number of tokens for this request (for TPM limiting)
        """
        async with self._lock:
            # Check RPM
            if self.rpm_bucket:
                wait_time = self.rpm_bucket.wait_time(1)
                if wait_time > 0:
                    logger.debug("Rate limit wait (RPM)", wait_seconds=wait_time)
                    await asyncio.sleep(wait_time)
                self.rpm_bucket.try_acquire(1)

            # Check TPM
            if self.tpm_bucket and tokens > 0:
                wait_time = self.tpm_bucket.wait_time(tokens)
                if wait_time > 0:
                    logger.debug("Rate limit wait (TPM)", wait_seconds=wait_time, tokens=tokens)
                    await asyncio.sleep(wait_time)
                self.tpm_bucket.try_acquire(tokens)

    def acquire_sync(self, tokens: int = 0) -> None:
        """Synchronous version of acquire."""
        # Check RPM
        if self.rpm_bucket:
            wait_time = self.rpm_bucket.wait_time(1)
            if wait_time > 0:
                logger.debug("Rate limit wait (RPM)", wait_seconds=wait_time)
                time.sleep(wait_time)
            self.rpm_bucket.try_acquire(1)

        # Check TPM
        if self.tpm_bucket and tokens > 0:
            wait_time = self.tpm_bucket.wait_time(tokens)
            if wait_time > 0:
                logger.debug("Rate limit wait (TPM)", wait_seconds=wait_time, tokens=tokens)
                time.sleep(wait_time)
            self.tpm_bucket.try_acquire(tokens)


class RateLimiterRegistry:
    """Registry of rate limiters for different providers."""

    def __init__(self):
        self._limiters: dict[str, TokenBucketRateLimiter] = {}

    def register(
        self,
        provider: str,
        rpm: Optional[int] = None,
        tpm: Optional[int] = None,
    ) -> None:
        """Register a rate limiter for a provider."""
        self._limiters[provider] = TokenBucketRateLimiter(rpm=rpm, tpm=tpm)

    def get(self, provider: str) -> Optional[TokenBucketRateLimiter]:
        """Get rate limiter for a provider."""
        return self._limiters.get(provider)

    async def acquire(self, provider: str, tokens: int = 0) -> None:
        """Acquire rate limit for a provider."""
        limiter = self._limiters.get(provider)
        if limiter:
            await limiter.acquire(tokens)

    def acquire_sync(self, provider: str, tokens: int = 0) -> None:
        """Synchronous acquire for a provider."""
        limiter = self._limiters.get(provider)
        if limiter:
            limiter.acquire_sync(tokens)

    @classmethod
    def from_config(cls, rate_limits: dict[str, int]) -> "RateLimiterRegistry":
        """Create registry from config dict."""
        registry = cls()
        for provider, rpm in rate_limits.items():
            registry.register(provider, rpm=rpm)
        return registry


# Default rate limits based on common API limits
DEFAULT_RATE_LIMITS = {
    "openai": {"rpm": 500, "tpm": 150000},
    "google": {"rpm": 60, "tpm": 1000000},
    "llama_cloud": {"rpm": 30, "tpm": None},
    "landing_ai": {"rpm": 60, "tpm": None},
}


def create_default_registry() -> RateLimiterRegistry:
    """Create registry with default rate limits."""
    registry = RateLimiterRegistry()
    for provider, limits in DEFAULT_RATE_LIMITS.items():
        registry.register(provider, rpm=limits["rpm"], tpm=limits.get("tpm"))
    return registry
