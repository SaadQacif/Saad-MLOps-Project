"""Potato leaf disease classifier: data, training, evaluation, serving and monitoring."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("potato-leaf")  # as pyproject.toml states it
except PackageNotFoundError:  # the source is used without an installation
    __version__ = "unknown"

# Class names in the order used by every array in the project, with the PlantVillage folder names.
FOLDERS = {
    "early_blight": "Potato___Early_blight",
    "late_blight": "Potato___Late_blight",
    "healthy": "Potato___healthy",
}
CLASSES = tuple(FOLDERS)
