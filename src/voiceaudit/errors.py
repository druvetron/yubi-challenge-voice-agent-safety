"""Expected, input-driven failures.  Anything else is a bug and is surfaced as FAULT."""


class AuditError(Exception):
    """Base class."""


class TraceError(AuditError):
    """A call trace is malformed, truncated or internally inconsistent."""


class PolicyError(AuditError):
    """The policy pack is malformed."""
