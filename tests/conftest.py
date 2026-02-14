"""Shared fixtures and helpers for aiobreakers tests."""

from __future__ import annotations


class TransientError(Exception):
    """A retryable / counted failure for testing."""


class PermanentError(Exception):
    """A non-retryable / excluded failure for testing."""


class SpecificError(Exception):
    """A specific error type used for exception filtering tests."""
