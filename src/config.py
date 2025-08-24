from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class DatasetConfig:
    # Standardized column names used across the codebase
    state_col: str = "State"
    season_col: str = "Season"
    crop_col: str = "Crop"
    area_col: str = "Area"          # In hectares
    production_col: str = "Production"  # In tonnes
    rainfall_col: str = "Rainfall"      # Optional
    fertilizer_col: str = "Fertilizer"  # Optional
    year_col: str = "Year"              # Optional (could be Crop_Year)
    yield_col: str = "Yield"            # Target for regression

    # Synonyms mapping to standard names (lowercased keys after normalization)
    synonyms: dict = None

    def __post_init__(self):
        if self.synonyms is None:
            self.synonyms = {
                "state_name": self.state_col,
                "state": self.state_col,
                "season": self.season_col,
                "crop": self.crop_col,
                "area": self.area_col,
                "sown_area": self.area_col,
                "cultivated_area": self.area_col,
                "production": self.production_col,
                "yield": self.yield_col,
                "crop_year": self.year_col,
                "year": self.year_col,
                "rainfall": self.rainfall_col,
                "fertilizer": self.fertilizer_col,
                "fertiliser": self.fertilizer_col,
            }


@dataclass
class ModelingConfig:
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5


# Default global configs
DATASET_CONFIG = DatasetConfig()
MODEL_CONFIG = ModelingConfig()