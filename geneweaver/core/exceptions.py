"""Domain exceptions."""
class GeneWeaverError(Exception):
    """Base error for expected application failures."""

class FastaFormatError(GeneWeaverError, ValueError):
    """Invalid or empty FASTA input."""

class BackendUnavailableError(GeneWeaverError, RuntimeError):
    """A requested optional execution backend is unavailable."""
