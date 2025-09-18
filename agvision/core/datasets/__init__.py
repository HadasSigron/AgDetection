"""Package init (placeholder)."""
from core.datasets.factory import register_dataset
from core.datasets.coco_detection import COCODetectionAdapter
from core.datasets.masks_segmentation import MaskSegmentationFolderAdapter
from core.datasets.classification_folder import ClassificationFolder  # אם קיים

register_dataset("coco_detection", COCODetectionAdapter.build_from_config)
register_dataset("masks_segmentation", MaskSegmentationFolderAdapter.build_from_config)

# אופציונלי – אליאסים:
register_dataset("coco", COCODetectionAdapter.build_from_config)
register_dataset("segmentation", MaskSegmentationFolderAdapter.build_from_config)
register_dataset("masks",              MaskSegmentationFolderAdapter.build_from_config)  



# אם יש adapter לקלאסיפיקציה:
try:
    register_dataset("classification_folder", ClassificationFolder.build_from_config)
    register_dataset("classification",        ClassificationFolder.build_from_config)
except Exception:
    pass

from core.datasets.factory import register_dataset
from core.datasets.masks_segmentation import MaskSegmentationFolderAdapter
