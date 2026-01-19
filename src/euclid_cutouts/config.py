from dataclasses import dataclass, field
from typing import List, Union, Optional
from astropy import units as u

@dataclass
class CutoutConfig:
    bands: List[str]            # e.g., ["VIS"] or ["NISP_Y", "NISP_J", "NISP_H"]
    size: float                 # Cutout size (default is pixels)
    size_unit: str = "pixels"   # "pixels", "arcsec", or "arcmin"
    max_workers: int = 4        # Parallel download workers
    request_delay: float = 0.1  # Seconds between requests
    skip_partial: bool = True   # Skip cutouts with partial coverage
    resume: bool = True         # Check manifest to skip already-processed sources
    output_dir: str = "."       # Output directory for HDF5 files
    manifest_path: str = "manifest.csv"

    def get_angular_size(self, band: str) -> u.Quantity:
        """Convert size to angular units if needed, based on band pixel scale."""
        if self.size_unit == "pixels":
            # Default pixel scales: VIS=0.1, NISP=0.3
            scale = 0.1 if band.upper() == "VIS" else 0.3
            return (self.size * scale) * u.arcsec
        elif self.size_unit == "arcsec":
            return self.size * u.arcsec
        elif self.size_unit == "arcmin":
            return self.size * u.arcmin
        else:
            raise ValueError(f"Unknown size unit: {self.size_unit}")

    def get_pixel_size(self, band: str) -> int:
        """Get size in pixels for a given band."""
        if self.size_unit == "pixels":
            return int(round(self.size))
        
        target_angular = self.get_angular_size(band)
        scale = 0.1 if band.upper() == "VIS" else 0.3
        pix_size = (target_angular.to(u.arcsec).value / scale)
        return int(round(pix_size))
