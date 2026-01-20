from astropy.coordinates import SkyCoord
from astropy import units as u
from astroquery.ipac.irsa import Irsa
from astropy.table import Table, vstack
from typing import Dict, List, Tuple
import logging

logger = logging.getLogger(__name__)

class ImageQueryManager:
    def __init__(self, collection: str = 'euclid_DpdMerBksMosaic'):
        self.collection = collection
        self._tile_cache: Dict[Tuple[float, float], Table] = {}

    def query_tiles(self, coords: SkyCoord, radius: u.Quantity = 10 * u.arcsec) -> Table:
        """Query IRSA SIA for tiles covering a given coordinate."""
        # Use a coarse cache key based on rounded RA/Dec (e.g., nearest 0.1 deg)
        # to avoid redundant queries for nearby sources in the same tile.
        cache_key = (round(coords.ra.deg, 1), round(coords.dec.deg, 1))
        
        if cache_key in self._tile_cache:
            return self._tile_cache[cache_key]

        try:
            logger.info(f"Querying IRSA SIA for {coords.ra.deg}, {coords.dec.deg}")
            results = Irsa.query_sia(pos=(coords, radius), collection=self.collection)
            if len(results) > 0:
                # Filter for science images
                results = results[results['dataproduct_subtype'] == 'science']
            self._tile_cache[cache_key] = results
            return results
        except Exception as e:
            logger.error(f"SIA query failed for {coords}: {e}")
            return Table()

    def get_urls_for_bands(self, tile_table: Table, requested_bands: List[str]) -> Dict[str, Tuple[str, str]]:
        """Extract URLs and ObsIDs for specific bands from the SIA results table."""
        results = {}
        for row in tile_table:
            instrument = str(row['instrument_name']).upper()
            bandpass = str(row['energy_bandpassname']).upper()
            
            # Normalize band name
            if instrument == "VIS":
                band_id = "VIS"
            else:
                band_id = f"{instrument}_{bandpass}"
            
            if band_id in requested_bands:
                results[band_id] = (row['access_url'], row['obs_id'])
        
        return results
