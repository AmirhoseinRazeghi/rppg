"""Core package for video acquisition, multi-ROI extraction, DSP, and validation."""

from core.dsp_engine import AlgorithmType, DSPEngine, DSPResult
from core.roi_extractor import MultiROIExtractor, ROIExtractionResult, ROIRegionData
from core.validator import BenchmarkValidator, DatasetFormatError, ValidationReport
from core.video_source import BaseVideoSource, DatasetVideoSource, MobileStreamSource, WebcamSource

__all__ = [
    "BaseVideoSource", "WebcamSource", "DatasetVideoSource", "MobileStreamSource",
    "MultiROIExtractor", "ROIExtractionResult", "ROIRegionData",
    "AlgorithmType", "DSPEngine", "DSPResult",
    "BenchmarkValidator", "DatasetFormatError", "ValidationReport",
]
