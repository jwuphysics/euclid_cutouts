from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy import units as u
from typing import Optional
import numpy as np
import logging

logger = logging.getLogger(__name__)

def extract_cutout(url: str, coords: SkyCoord, size_pix: int, band: str) -> Optional[np.ndarray]:
    """Extract a cutout from a remote FITS file using fsspec."""
    try:
        # Use fsspec to open the file lazily
        with fits.open(url, use_fsspec=True) as hdu:
            header = hdu[0].header
            wcs = WCS(header)
            
            # Extract cutout. Cutout2D handles the logic of reading only necessary pixels.
            # hdu[0].section is a special fsspec-enabled object for remote slicing.
            cutout = Cutout2D(
                hdu[0].section, 
                position=coords, 
                size=size_pix, 
                wcs=wcs,
                mode='partial' # Allow partial if we want to handle edge cases later
            )
            
            # requirement: if galaxy is partially missing, skip it if skip_partial is True
            # For now, let's check if the cutout is full
            if cutout.data.shape != (size_pix, size_pix):
                return None
                
            # Check for NaNs or all zeros if needed, but basic shape check is first
            if np.all(np.isnan(cutout.data)) or np.all(cutout.data == 0):
                return None
                
            return cutout.data.astype(np.float32)
            
    except Exception as e:
        logger.error(f"Failed to extract cutout from {url}: {e}")
        return None
