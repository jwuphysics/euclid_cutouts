from astropy.coordinates import SkyCoord
from astropy import units as u
from astroquery.ipac.irsa import Irsa
from astropy.table import Table, vstack
from typing import Dict, List, Tuple, Optional, Set
from collections import defaultdict
import numpy as np
import logging

logger = logging.getLogger(__name__)


class TileIndex:
    """
    Spatial index for efficiently grouping sources by tile.
    
    Uses a coarse grid (default 0.5°) to batch SIA queries, then maps
    sources to their covering tiles. This reduces the number of SIA
    queries from O(N_sources) to O(N_tiles).
    """
    
    def __init__(self, grid_size_deg: float = 0.5):
        self.grid_size = grid_size_deg
        self._grid_cache: Dict[Tuple[int, int], Table] = {}
        self._tile_to_url: Dict[str, Dict[str, Tuple[str, str]]] = {}  # tile_id -> {band: (url, obs_id)}
    
    def _grid_key(self, ra: float, dec: float) -> Tuple[int, int]:
        """Convert RA/Dec to grid cell key."""
        ra_idx = int(ra / self.grid_size)
        dec_idx = int((dec + 90) / self.grid_size)  # Shift dec to positive range
        return (ra_idx, dec_idx)
    
    def _unique_grid_keys(self, coords: SkyCoord) -> Set[Tuple[int, int]]:
        """Get unique grid cells for a set of coordinates."""
        keys = set()
        for ra, dec in zip(coords.ra.deg, coords.dec.deg):
            keys.add(self._grid_key(ra, dec))
        return keys


class ImageQueryManager:
    """
    Manages SIA queries to IRSA with efficient tile caching and batch operations.
    
    Key optimizations:
    - Coarse grid-based caching to minimize redundant SIA queries
    - Batch query support for processing multiple sources at once
    - Tile-to-source grouping for efficient FITS file reuse
    """
    
    def __init__(self, collection: str = 'euclid_DpdMerBksMosaic', cache_grid_size: float = 0.5):
        self.collection = collection
        self.cache_grid_size = cache_grid_size
        self._grid_cache: Dict[Tuple[int, int], Table] = {}
        self._query_count = 0
    
    def _grid_key(self, ra: float, dec: float) -> Tuple[int, int]:
        """Convert RA/Dec to grid cell key for caching."""
        ra_idx = int(ra / self.cache_grid_size)
        dec_idx = int((dec + 90) / self.cache_grid_size)
        return (ra_idx, dec_idx)

    def query_tiles(self, coords: SkyCoord, radius: u.Quantity = 10 * u.arcsec) -> Table:
        """Query IRSA SIA for tiles covering a given coordinate."""
        cache_key = self._grid_key(coords.ra.deg, coords.dec.deg)
        
        if cache_key in self._grid_cache:
            return self._grid_cache[cache_key]

        try:
            logger.debug(f"Querying IRSA SIA for grid cell {cache_key}")
            self._query_count += 1
            
            # Query with larger radius to cover the grid cell
            query_radius = max(radius, self.cache_grid_size * u.deg * np.sqrt(2) / 2)
            results = Irsa.query_sia(pos=(coords, query_radius), collection=self.collection)
            
            if len(results) > 0:
                results = results[results['dataproduct_subtype'] == 'science']
            
            self._grid_cache[cache_key] = results
            return results
            
        except Exception as e:
            logger.error(f"SIA query failed for {coords}: {e}")
            return Table()
    
    def batch_query_tiles(
        self, 
        coords_list: List[SkyCoord],
        radius: u.Quantity = 10 * u.arcsec
    ) -> Dict[int, Table]:
        """
        Query SIA for multiple coordinates.
        
        Each source is queried individually to ensure correct tile assignment,
        but results are cached by rounded coordinate to avoid duplicate queries
        for sources at identical positions.
        
        Parameters
        ----------
        coords_list : List[SkyCoord]
            List of coordinates to query
        radius : Quantity
            Search radius for SIA queries
            
        Returns
        -------
        Dict[int, Table]
            Mapping of source index -> SIA results table
        """
        # Cache by rounded coordinates (0.01 deg ~ 36 arcsec) to avoid
        # duplicate queries for sources at effectively the same position
        coord_cache: Dict[Tuple[float, float], Table] = {}
        results: Dict[int, Table] = {}
        
        unique_positions = 0
        for i, coord in enumerate(coords_list):
            # Round to ~36 arcsec for caching identical positions
            cache_key = (round(coord.ra.deg, 2), round(coord.dec.deg, 2))
            
            if cache_key in coord_cache:
                results[i] = coord_cache[cache_key]
            else:
                unique_positions += 1
                try:
                    self._query_count += 1
                    table = Irsa.query_sia(pos=(coord, radius), collection=self.collection)
                    if len(table) > 0:
                        table = table[table['dataproduct_subtype'] == 'science']
                    coord_cache[cache_key] = table
                    results[i] = table
                except Exception as e:
                    logger.error(f"SIA query failed for source {i} at {coord}: {e}")
                    results[i] = Table()
        
        logger.info(f"Batch query: {len(coords_list)} sources, {unique_positions} unique positions queried")
        
        return results

    def group_sources_by_tile(
        self,
        sources: List[dict],
        requested_bands: List[str]
    ) -> Dict[str, List[Tuple[int, dict, Dict[str, Tuple[str, str]]]]]:
        """
        Group sources by the tile(s) that cover them.
        
        This is the key optimization for batch processing: instead of opening
        each FITS file once per source, we open each file once and extract
        all cutouts for sources on that tile.
        
        Parameters
        ----------
        sources : List[dict]
            List of source dictionaries with 'ra' and 'dec' keys
        requested_bands : List[str]
            Bands to retrieve (e.g., ['VIS', 'NISP_Y'])
            
        Returns
        -------
        Dict[str, List[Tuple[int, dict, Dict[str, Tuple[str, str]]]]]
            Mapping of tile_id -> [(source_index, source_dict, {band: (url, obs_id)}), ...]
        """
        # Build coordinates list
        coords_list = [
            SkyCoord(s['ra'], s['dec'], unit='deg') 
            for s in sources
        ]
        
        # Batch query all sources
        sia_results = self.batch_query_tiles(coords_list)
        
        # Group by tile
        tile_groups: Dict[str, List[Tuple[int, dict, Dict[str, Tuple[str, str]]]]] = defaultdict(list)
        no_coverage: List[int] = []
        
        for idx, source in enumerate(sources):
            tile_table = sia_results.get(idx, Table())
            
            if len(tile_table) == 0:
                no_coverage.append(idx)
                continue
            
            # Get URLs for requested bands
            urls_by_band = self.get_urls_for_bands(tile_table, requested_bands)
            
            if not urls_by_band:
                no_coverage.append(idx)
                continue
            
            # Use the first matching tile's obs_id as the grouping key
            first_band = list(urls_by_band.keys())[0]
            tile_id = urls_by_band[first_band][1]  # obs_id
            
            tile_groups[tile_id].append((idx, source, urls_by_band))
        
        logger.info(
            f"Grouped {len(sources)} sources into {len(tile_groups)} tiles "
            f"({len(no_coverage)} with no coverage)"
        )
        
        return tile_groups

    def get_urls_for_bands(self, tile_table: Table, requested_bands: List[str]) -> Dict[str, Tuple[str, str]]:
        """Extract URLs and ObsIDs for specific bands from the SIA results table."""
        results = {}
        
        # Expand NISP to sub-bands if present
        expanded_bands = []
        for band in requested_bands:
            if band == "NISP":
                expanded_bands.extend(["NISP_Y", "NISP_J", "NISP_H"])
            else:
                expanded_bands.append(band)
        
        for row in tile_table:
            instrument = str(row['instrument_name']).upper()
            bandpass = str(row['energy_bandpassname']).upper()
            
            # Normalize band name
            if instrument == "VIS":
                band_id = "VIS"
            else:
                band_id = f"{instrument}_{bandpass}"
            
            if band_id in expanded_bands and band_id not in results:
                results[band_id] = (row['access_url'], row['obs_id'])
        
        return results
    
    @property
    def query_count(self) -> int:
        """Number of SIA queries made (for monitoring)."""
        return self._query_count
