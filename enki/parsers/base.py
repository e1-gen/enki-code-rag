"""Extractor interface: file -> normalized IR (ExtractedFile)."""

from __future__ import annotations

import abc

from enki.core.models import ExtractedFile

EXTRACTOR_VERSION = "0.1.0"


class Extractor(abc.ABC):
    """Deterministic tree-sitter based extractor for one language."""

    language_name: str
    extractor_name: str
    file_extensions: tuple[str, ...]

    @abc.abstractmethod
    def extract(self, file_path: str, source: bytes) -> ExtractedFile:
        """Parse source bytes and produce normalized IR. Pure function of input."""

    def handles(self, file_path: str) -> bool:
        return file_path.lower().endswith(self.file_extensions)