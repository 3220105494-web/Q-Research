"""Structured exceptions for the data layer."""


class DataError(Exception):
    """Base exception for all data layer errors."""


class IngestError(DataError):
    """Error during data ingestion."""


class ValidationError(DataError):
    """Data validation failed."""


class SchemaError(DataError):
    """Schema mismatch or violation."""


class StorageError(DataError):
    """Storage write/read error."""


class QueryError(DataError):
    """DuckDB query error."""


class NetworkError(DataError):
    """Network-dependent operation failed (e.g. baostock)."""


class AdapterNotFoundError(DataError):
    """No adapter registered for the requested source."""
