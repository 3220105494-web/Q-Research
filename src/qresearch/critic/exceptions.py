"""Critic-specific exceptions."""


class CriticError(Exception):
    """Base critic error."""
    pass


class TestEvidenceAccessForbiddenError(CriticError):
    """Raised when TEST-scoped evidence is accessed in PRE_TEST mode."""
    pass


class EvidenceMissingError(CriticError):
    """Raised when required evidence is missing."""
    pass


class EvidenceCorruptedError(CriticError):
    """Raised when evidence fails integrity check."""
    pass


class RuleNotApplicableError(CriticError):
    """Raised when a rule cannot be evaluated given available evidence."""
    pass


class CriticBlockedError(CriticError):
    """Raised when a blocking rule prevents further evaluation."""
    pass
