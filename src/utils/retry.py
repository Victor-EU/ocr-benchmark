"""Retry decorators with exponential backoff."""

from __future__ import annotations

import asyncio
import functools
import random
import time
from typing import Any, Callable, Optional, Tuple, Type

import structlog

from ..errors import RateLimitError, TimeoutError, APIError

logger = structlog.get_logger()


def with_retry(
    max_attempts: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retry_on: Optional[tuple[Type[Exception], ...]] = None,
    on_retry: Optional[Callable[[Exception, int], None]] = None,
) -> Callable:
    """
    Decorator for synchronous functions with exponential backoff retry.

    Args:
        max_attempts: Maximum number of attempts
        initial_delay: Initial delay between retries in seconds
        max_delay: Maximum delay between retries
        exponential_base: Base for exponential backoff
        jitter: Add random jitter to delays
        retry_on: Tuple of exception types to retry on (default: common errors)
        on_retry: Callback function called on each retry with (exception, attempt)
    """
    if retry_on is None:
        retry_on = (RateLimitError, TimeoutError, APIError, ConnectionError)

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception: Optional[Exception] = None

            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except retry_on as e:
                    last_exception = e

                    if attempt == max_attempts:
                        logger.error(
                            "Max retries exceeded",
                            function=func.__name__,
                            attempts=max_attempts,
                            error=str(e),
                        )
                        raise

                    # Calculate delay
                    delay = min(initial_delay * (exponential_base ** (attempt - 1)), max_delay)

                    # Handle rate limit with retry-after
                    if isinstance(e, RateLimitError) and e.retry_after:
                        delay = max(delay, e.retry_after)

                    # Add jitter
                    if jitter:
                        delay = delay * (0.5 + random.random())

                    logger.warning(
                        "Retrying after error",
                        function=func.__name__,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        delay=delay,
                        error=str(e),
                    )

                    if on_retry:
                        on_retry(e, attempt)

                    time.sleep(delay)

            # Should not reach here, but just in case
            if last_exception:
                raise last_exception

        return wrapper

    return decorator


def async_with_retry(
    max_attempts: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    exponential_base: float = 2.0,
    jitter: bool = True,
    retry_on: Optional[tuple[Type[Exception], ...]] = None,
    on_retry: Optional[Callable[[Exception, int], None]] = None,
) -> Callable:
    """
    Decorator for async functions with exponential backoff retry.

    Same parameters as with_retry.
    """
    if retry_on is None:
        retry_on = (RateLimitError, TimeoutError, APIError, ConnectionError)

    def decorator(func: Callable) -> Callable:
        @functools.wraps(func)
        async def wrapper(*args: Any, **kwargs: Any) -> Any:
            last_exception: Optional[Exception] = None

            for attempt in range(1, max_attempts + 1):
                try:
                    return await func(*args, **kwargs)
                except retry_on as e:
                    last_exception = e

                    if attempt == max_attempts:
                        logger.error(
                            "Max retries exceeded",
                            function=func.__name__,
                            attempts=max_attempts,
                            error=str(e),
                        )
                        raise

                    # Calculate delay
                    delay = min(initial_delay * (exponential_base ** (attempt - 1)), max_delay)

                    # Handle rate limit with retry-after
                    if isinstance(e, RateLimitError) and e.retry_after:
                        delay = max(delay, e.retry_after)

                    # Add jitter
                    if jitter:
                        delay = delay * (0.5 + random.random())

                    logger.warning(
                        "Retrying after error",
                        function=func.__name__,
                        attempt=attempt,
                        max_attempts=max_attempts,
                        delay=delay,
                        error=str(e),
                    )

                    if on_retry:
                        on_retry(e, attempt)

                    await asyncio.sleep(delay)

            # Should not reach here, but just in case
            if last_exception:
                raise last_exception

        return wrapper

    return decorator


class RetryState:
    """Track retry state across operations."""

    def __init__(self, max_attempts: int = 3):
        self.max_attempts = max_attempts
        self.attempt = 0
        self.last_error: Optional[Exception] = None
        self.total_delay = 0.0

    def should_retry(self, error: Exception) -> bool:
        """Check if we should retry after this error."""
        self.last_error = error
        self.attempt += 1
        return self.attempt < self.max_attempts

    def get_delay(
        self,
        initial_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
        jitter: bool = True,
    ) -> float:
        """Calculate the delay for the next retry."""
        delay = min(initial_delay * (exponential_base ** (self.attempt - 1)), max_delay)

        # Handle rate limit
        if isinstance(self.last_error, RateLimitError) and self.last_error.retry_after:
            delay = max(delay, self.last_error.retry_after)

        if jitter:
            delay = delay * (0.5 + random.random())

        self.total_delay += delay
        return delay

    def reset(self) -> None:
        """Reset retry state."""
        self.attempt = 0
        self.last_error = None
        self.total_delay = 0.0
