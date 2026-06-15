"""Structured exceptions for factor DSL."""


class FactorError(Exception):
    """Base factor error."""


class ParseError(FactorError):
    """DSL parsing failed."""


class ValidationError(FactorError):
    """Factor validation failed."""


class LeakageError(FactorError):
    """Future data leak detected."""


class ComplexityError(FactorError):
    """Expression exceeds complexity limits."""


class EvaluationError(FactorError):
    """Factor computation failed."""


class RegistryError(FactorError):
    """Factor registry operation failed."""
