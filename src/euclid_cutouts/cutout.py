from astropy.io import fits
from astropy.nddata import Cutout2D
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
from astropy import units as u
from typing import Optional, List, Tuple, Dict, Any
import numpy as np
import logging

logger = logging.getLogger(__name__)


def extract_cutout(url: str, coords: SkyCoord, size_pix: int, band: str) -> Optional[np.ndarray]:
    """
    Extract a single cutout from a remote FITS file using fsspec.
    
    Parameters
    ----------
    url : str
        URL to the FITS file
    coords : SkyCoord
        Center coordinates for the cutout
    size_pix : int
        Size of the cutout in pixels (square)
    band : str
        Band identifier (for logging)
        
    Returns
    -------
    Optional[np.ndarray]
        Cutout data as float32 array, or None if extraction failed
    """
    try:
        with fits.open(url, use_fsspec=True) as hdu:
            header = hdu[0].header
            wcs = WCS(header)
            
            cutout = Cutout2D(
                hdu[0].section, 
                position=coords, 
                size=size_pix, 
                wcs=wcs,
                mode='partial'
            )
            
            if cutout.data.shape != (size_pix, size_pix):
                return None
                
            if np.all(np.isnan(cutout.data)) or np.all(cutout.data == 0):
                return None
                
            return cutout.data.astype(np.float32)
            
    except Exception as e:
        logger.error(f"Failed to extract cutout from {url}: {e}")
        return None


def extract_cutouts_from_tile(
    url: str,
    sources: List[Tuple[int, dict, int]],  # (source_idx, source_dict, size_pix)
    band: str
) -> List[Tuple[int, Optional[np.ndarray]]]:
    """
    Extract multiple cutouts from a single FITS tile.
    
    This is a key optimization: instead of opening the FITS file once per source,
    we open it once and extract all cutouts for sources on that tile.
    
    Parameters
    ----------
    url : str
        URL to the FITS file
    sources : List[Tuple[int, dict, int]]
        List of (source_index, source_dict, size_pix) tuples
        source_dict must have 'ra' and 'dec' keys
    band : str
        Band identifier (for logging)
        
    Returns
    -------
    List[Tuple[int, Optional[np.ndarray]]]
        List of (source_index, cutout_data) tuples
    """
    results = []
    
    try:
        with fits.open(url, use_fsspec=True) as hdu:
            header = hdu[0].header
            wcs = WCS(header)
            data_section = hdu[0].section
            
            for source_idx, source, size_pix in sources:
                try:
                    coords = SkyCoord(source['ra'], source['dec'], unit='deg')
                    
                    cutout = Cutout2D(
                        data_section, 
                        position=coords, 
                        size=size_pix, 
                        wcs=wcs,
                        mode='partial'
                    )
                    
                    # Validate cutout
                    if cutout.data.shape != (size_pix, size_pix):
                        logger.debug(f"Source {source_idx}: partial cutout, skipping")
                        results.append((source_idx, None))
                        continue
                        
                    if np.all(np.isnan(cutout.data)) or np.all(cutout.data == 0):
                        logger.debug(f"Source {source_idx}: empty cutout, skipping")
                        results.append((source_idx, None))
                        continue
                    
                    results.append((source_idx, cutout.data.astype(np.float32)))
                    
                except Exception as e:
                    logger.warning(f"Failed to extract cutout for source {source_idx}: {e}")
                    results.append((source_idx, None))
                    
    except Exception as e:
        logger.error(f"Failed to open FITS file {url}: {e}")
        # Return None for all sources
        for source_idx, _, _ in sources:
            results.append((source_idx, None))
    
    return results


def extract_multiband_cutouts_from_tiles(
    band_urls: Dict[str, str],
    sources: List[Tuple[int, dict]],
    size_pix_by_band: Dict[str, int]
) -> List[Tuple[int, Dict[str, Optional[np.ndarray]]]]:
    """
    Extract cutouts for multiple bands from their respective tiles.
    
    Parameters
    ----------
    band_urls : Dict[str, str]
        Mapping of band -> FITS URL
    sources : List[Tuple[int, dict]]
        List of (source_index, source_dict) tuples
    size_pix_by_band : Dict[str, int]
        Mapping of band -> cutout size in pixels
        
    Returns
    -------
    List[Tuple[int, Dict[str, Optional[np.ndarray]]]]
        List of (source_index, {band: cutout_data}) tuples
    """
    # Initialize results dict for each source
    results: Dict[int, Dict[str, Optional[np.ndarray]]] = {
        idx: {} for idx, _ in sources
    }
    
    # Extract from each band's tile
    for band, url in band_urls.items():
        size_pix = size_pix_by_band.get(band, 64)
        
        # Prepare source list for this band
        band_sources = [(idx, src, size_pix) for idx, src in sources]
        
        # Extract all cutouts from this tile
        band_results = extract_cutouts_from_tile(url, band_sources, band)
        
        # Merge into results
        for source_idx, cutout in band_results:
            results[source_idx][band] = cutout
    
    return [(idx, bands) for idx, bands in results.items()]
