from dataclasses import dataclass, field
from typing import List, Union, Optional
from astropy import units as u


@dataclass
class CutoutConfig:
    """
    Configuration for cutout extraction.
    
    Attributes
    ----------
    bands : List[str]
        Target bands to extract (e.g., ["VIS"] or ["NISP"])
    size : float
        Cutout size (interpretation depends on size_unit)
    size_unit : str
        Units for size: "pixels", "arcsec", or "arcmin"
    max_workers : int
        Number of parallel workers for tile processing
    request_delay : float
        Delay in seconds between FITS file accesses (rate limiting)
    skip_partial : bool
        Whether to skip cutouts with partial coverage
    resume : bool
        Whether to skip already-processed sources based on manifest
    output_dir : str
        Output directory for HDF5 files
    manifest_path : str
        Path to manifest CSV file
    hdf5_buffer_size : int
        Number of cutouts to buffer before flushing to HDF5
    max_concurrent_tiles : int
        Maximum number of tiles to process concurrently
    """
    
    bands: List[str]
    size: float
    size_unit: str = "pixels"
    max_workers: int = 4
    request_delay: float = 0.05  # Reduced from 0.1 for better throughput
    skip_partial: bool = True
    resume: bool = True
    output_dir: str = "."
    manifest_path: str = "manifest.csv"
    hdf5_buffer_size: int = 1000
    max_concurrent_tiles: int = 10

    # Pixel scales in arcsec/pixel
    PIXEL_SCALES = {
        "VIS": 0.1,
        "NISP": 0.3,
        "NISP_Y": 0.3,
        "NISP_J": 0.3,
        "NISP_H": 0.3,
    }

    def get_pixel_scale(self, band: str) -> float:
        """Get pixel scale in arcsec/pixel for a given band."""
        band_upper = band.upper()
        if band_upper in self.PIXEL_SCALES:
            return self.PIXEL_SCALES[band_upper]
        # Default to NISP scale for unknown bands
        return 0.3

    def get_angular_size(self, band: str) -> u.Quantity:
        """
        Convert size to angular units if needed, based on band pixel scale.
        
        Parameters
        ----------
        band : str
            Band name (VIS, NISP, NISP_Y, etc.)
            
        Returns
        -------
        u.Quantity
            Angular size in arcsec
        """
        if self.size_unit == "pixels":
            scale = self.get_pixel_scale(band)
            return (self.size * scale) * u.arcsec
        elif self.size_unit == "arcsec":
            return self.size * u.arcsec
        elif self.size_unit == "arcmin":
            return self.size * u.arcmin
        else:
            raise ValueError(f"Unknown size unit: {self.size_unit}")

    def get_pixel_size(self, band: str) -> int:
        """
        Get size in pixels for a given band.
        
        Parameters
        ----------
        band : str
            Band name (VIS, NISP, NISP_Y, etc.)
            
        Returns
        -------
        int
            Size in pixels (rounded to nearest integer)
        """
        if self.size_unit == "pixels":
            return int(round(self.size))
        
        target_angular = self.get_angular_size(band)
        scale = self.get_pixel_scale(band)
        pix_size = (target_angular.to(u.arcsec).value / scale)
        return int(round(pix_size))
    
    def validate(self) -> None:
        """Validate configuration parameters."""
        valid_bands = {"VIS", "NISP", "NISP_Y", "NISP_J", "NISP_H"}
        for band in self.bands:
            if band.upper() not in valid_bands:
                raise ValueError(f"Unknown band: {band}. Valid bands: {valid_bands}")
        
        if self.size <= 0:
            raise ValueError(f"Size must be positive, got {self.size}")
        
        if self.max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {self.max_workers}")
        
        if self.hdf5_buffer_size < 1:
            raise ValueError(f"hdf5_buffer_size must be >= 1, got {self.hdf5_buffer_size}")
