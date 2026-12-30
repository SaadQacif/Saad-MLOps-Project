"""Potato leaf disease classifier: data, training, evaluation, serving and monitoring."""

__version__ = "1.0.0"

# Class names in the order used by every array in the project, with the PlantVillage folder names.
FOLDERS = {
    "early_blight": "Potato___Early_blight",
    "late_blight": "Potato___Late_blight",
    "healthy": "Potato___healthy",
}
CLASSES = tuple(FOLDERS)
