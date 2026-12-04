"""Validate ONNX models against a context-free grammar of the ONNX schema."""
from .parser import ParseResult, Violation, parse_file, parse_model

__all__ = ["ParseResult", "Violation", "parse_file", "parse_model"]
