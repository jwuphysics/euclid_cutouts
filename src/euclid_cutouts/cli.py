import numpy as np
import argparse
import logging
import sys
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from dataclasses import asdict
from typing import Dict, List, Tuple, Optional

from astropy.coordinates import SkyCoord
from astropy import units as u

from .config import CutoutConfig
from .catalog import load_catalog
from .query import ImageQueryManager
from .cutout import extract_cutout, extract_cutouts_from_tile
from .io import HDF5Writer, ManifestLogger

logging.basicConfig(
    level=logging.INFO, 
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def process_tile_batch(
    tile_id: str,
    tile_sources: List[Tuple[int, dict, Dict[str, Tuple[str, str]]]],
    target_name: str,
    config: CutoutConfig,
    writers: Dict[str, HDF5Writer],
    manifest: ManifestLogger
) -> List[Tuple[str, str, str]]:
    """
    Process all sources on a single tile.
    
    This is the core optimization: instead of opening the FITS file once per source,
    we open it once and extract all cutouts for sources on that tile.
    
    Parameters
    ----------
    tile_id : str
        Tile identifier
    tile_sources : List[Tuple[int, dict, Dict[str, Tuple[str, str]]]]
        List of (source_index, source_dict, {band: (url, obs_id)}) tuples
    target_name : str
        Target name (VIS, NISP, or specific band)
    config : CutoutConfig
        Configuration object
    writers : Dict[str, HDF5Writer]
        HDF5 writers by target name
    manifest : ManifestLogger
        Manifest logger for tracking status
        
    Returns
    -------
    List[Tuple[str, str, str]]
        List of (source_id, target_name, status) tuples
    """
    results = []
    
    # Determine which bands to extract
    if target_name == "NISP":
        sub_bands = ["NISP_Y", "NISP_J", "NISP_H"]
    else:
        sub_bands = [target_name]
    
    # Group sources by the URL they need (same tile = same URL for each band)
    # All sources in tile_sources should have the same URLs for each band
    if not tile_sources:
        return results
    
    # Get URLs from first source (all sources on same tile have same URLs)
    _, _, first_urls = tile_sources[0]
    
    # Check if we have all required bands
    missing_bands = [b for b in sub_bands if b not in first_urls]
    if missing_bands:
        # Log partial coverage for all sources
        for _, source, _ in tile_sources:
            source_id = source.get('id', f"{source['ra']}_{source['dec']}")
            size_pix = config.get_pixel_size(sub_bands[0] if sub_bands else target_name)
            manifest.log(
                source_id, source['ra'], source['dec'], target_name,
                f"partial_coverage_missing_{'_'.join(missing_bands)}",
                tile_id=tile_id, size_pix=size_pix
            )
            results.append((source_id, target_name, "partial_coverage"))
        return results
    
    # Extract cutouts for each band
    band_cutouts: Dict[str, Dict[int, Optional[np.ndarray]]] = {}
    
    for band in sub_bands:
        url = first_urls[band][0]
        size_pix = config.get_pixel_size(band)
        
        # Prepare sources for extraction
        sources_for_band = [
            (idx, source, size_pix) 
            for idx, source, _ in tile_sources
        ]
        
        # Add rate limiting delay before each FITS access
        if config.request_delay > 0:
            time.sleep(config.request_delay)
        
        # Extract all cutouts from this tile in one FITS open
        logger.debug(f"Extracting {len(sources_for_band)} cutouts from tile {tile_id}, band {band}")
        band_results = extract_cutouts_from_tile(url, sources_for_band, band)
        
        band_cutouts[band] = {idx: cutout for idx, cutout in band_results}
    
    # Assemble final results and write to HDF5
    for idx, source, urls in tile_sources:
        source_id = source.get('id', f"{source['ra']}_{source['dec']}")
        ra, dec = source['ra'], source['dec']
        
        # Check if all bands succeeded
        all_cutouts = [band_cutouts[b].get(idx) for b in sub_bands]
        
        if any(c is None for c in all_cutouts):
            # Find which band(s) failed
            failed_bands = [b for b in sub_bands if band_cutouts[b].get(idx) is None]
            size_pix = config.get_pixel_size(sub_bands[0] if sub_bands else target_name)
            manifest.log(
                source_id, ra, dec, target_name, 
                f"failed_extraction_{'_'.join(failed_bands)}",
                tile_id=tile_id, size_pix=size_pix
            )
            results.append((source_id, target_name, "failed_extraction"))
            continue
        
        # Stack for NISP, single array for VIS
        if target_name == "NISP":
            final_image = np.stack(all_cutouts, axis=0)  # Shape (3, H, W)
        else:
            final_image = all_cutouts[0]  # Shape (H, W)
        
        # Write to HDF5 (buffered)
        size_pix = config.get_pixel_size(sub_bands[0] if sub_bands else target_name)
        writers[target_name].append(final_image, ra, dec, source_id, tile_id)
        manifest.log(source_id, ra, dec, target_name, "success", tile_id=tile_id, size_pix=size_pix)
        results.append((source_id, target_name, "success"))
    
    return results


def process_source(source, target_name, config, query_manager, writers, manifest):
    """
    Legacy per-source processing function for backward compatibility.
    
    Prefer using process_tile_batch for better performance.
    """
    source_id = source.get('id')
    if source_id is None:
        if hasattr(source, 'index'):
            source_id = str(source.index)
        else:
            source_id = f"{source['ra']}_{source['dec']}"
    
    ra, dec = source['ra'], source['dec']
    coords = SkyCoord(ra, dec, unit='deg')
    
    if target_name == "NISP":
        sub_bands = ["NISP_Y", "NISP_J", "NISP_H"]
        ref_band = "NISP_Y"
    else:
        sub_bands = [target_name]
        ref_band = target_name
        
    if config.resume and manifest.is_processed(source_id, target_name):
        return (source_id, target_name, "skipped_resume")

    tile_table = query_manager.query_tiles(coords)
    if len(tile_table) == 0:
        size_pix = config.get_pixel_size(ref_band)
        manifest.log(source_id, ra, dec, target_name, "no_coverage", size_pix=size_pix)
        return (source_id, target_name, "no_coverage")

    urls_and_ids = query_manager.get_urls_for_bands(tile_table, sub_bands)
    
    missing_bands = [b for b in sub_bands if b not in urls_and_ids]
    if missing_bands:
        size_pix = config.get_pixel_size(ref_band)
        manifest.log(source_id, ra, dec, target_name, "partial_coverage_missing_" + "_".join(missing_bands), size_pix=size_pix)
        return (source_id, target_name, "partial_coverage")

    images = []
    tile_ids_found = []
    
    for b in sub_bands:
        url, tid = urls_and_ids[b]
        tile_ids_found.append(tid)
        
        if config.request_delay > 0:
            time.sleep(config.request_delay)
            
        size_pix = config.get_pixel_size(b)
        img = extract_cutout(url, coords, size_pix, b)
        
        if img is None:
            manifest.log(source_id, ra, dec, target_name, f"failed_extraction_{b}", tile_id=tid, size_pix=size_pix)
            return (source_id, target_name, f"failed_extraction_{b}")
            
        images.append(img)
    
    if target_name == "NISP":
        final_image = np.array(images)
    else:
        final_image = images[0]
        
    primary_tile_id = tile_ids_found[0]
    size_pix = config.get_pixel_size(ref_band)

    writers[target_name].append(final_image, ra, dec, source_id, primary_tile_id)
    manifest.log(source_id, ra, dec, target_name, "success", tile_id=primary_tile_id, size_pix=size_pix)
    
    return (source_id, target_name, "success")


def main():
    parser = argparse.ArgumentParser(description="Euclid Q1 MER Cutout Downloader")
    parser.add_argument("--catalog", required=True, help="Path to input catalog (FITS/CSV)")
    parser.add_argument("--output-dir", default=".", help="Output directory")
    parser.add_argument("--bands", nargs="+", default=["VIS"], 
                        help="Targets to download: VIS, NISP (groups Y,J,H), or specific bands")
    parser.add_argument("--size", type=float, default=128, help="Cutout size")
    parser.add_argument("--size-unit", choices=["pixels", "arcsec", "arcmin"], default="pixels", 
                        help="Units for size")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("--delay", type=float, default=0.05, 
                        help="Delay between tile accesses (seconds)")
    parser.add_argument("--manifest", default="manifest.csv", help="Path to manifest file")
    parser.add_argument("--no-resume", action="store_false", dest="resume", help="Disable resume")
    parser.add_argument("--hdf5-buffer", type=int, default=1000, 
                        help="Number of cutouts to buffer before writing to HDF5")
    parser.add_argument("--legacy-mode", action="store_true",
                        help="Use legacy per-source processing (slower, for debugging)")
    parser.set_defaults(resume=True)

    args = parser.parse_args()

    config = CutoutConfig(
        bands=args.bands,
        size=args.size,
        size_unit=args.size_unit,
        max_workers=args.workers,
        request_delay=args.delay,
        output_dir=args.output_dir,
        manifest_path=os.path.join(args.output_dir, args.manifest),
        resume=args.resume,
        hdf5_buffer_size=args.hdf5_buffer
    )

    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)

    # Load catalog
    logger.info(f"Loading catalog from {args.catalog}")
    catalog = load_catalog(args.catalog)
    logger.info(f"Loaded {len(catalog)} sources")

    # Initialize managers
    query_manager = ImageQueryManager()
    manifest = ManifestLogger(config.manifest_path, buffer_size=100)
    
    # Initialize writers with buffering
    writers = {}
    for target in config.bands:
        out_path = os.path.join(config.output_dir, f"cutouts_{target}.h5")
        
        if target == "NISP":
            pix_size = config.get_pixel_size("NISP_Y")
            shape = (3, pix_size, pix_size)
        else:
            pix_size = config.get_pixel_size(target)
            shape = (pix_size, pix_size)
            
        writers[target] = HDF5Writer(
            out_path, target, shape, asdict(config),
            buffer_size=config.hdf5_buffer_size
        )

    # Convert catalog to list of dicts
    sources = []
    for i, row in enumerate(catalog):
        source = {
            'ra': float(row['ra']),
            'dec': float(row['dec']),
            'id': row.get('id', str(i)),
            '_index': i
        }
        sources.append(source)

    # Filter already-processed sources if resuming
    if config.resume:
        original_count = len(sources)
        sources = [
            s for s in sources 
            if not all(manifest.is_processed(s['id'], t) for t in config.bands)
        ]
        skipped = original_count - len(sources)
        if skipped > 0:
            logger.info(f"Skipping {skipped} already-processed sources (resume mode)")

    if len(sources) == 0:
        logger.info("No sources to process")
        return

    start_time = time.time()
    total_success = 0
    total_failed = 0

    if args.legacy_mode:
        # Legacy per-source processing
        logger.info(f"Using legacy mode: processing {len(sources)} sources with {config.max_workers} workers")
        
        tasks = [(s, t) for s in sources for t in config.bands]
        
        with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
            future_to_task = {
                executor.submit(process_source, s, t, config, query_manager, writers, manifest): (s, t) 
                for s, t in tasks
            }
            
            for future in as_completed(future_to_task):
                res = future.result()
                if res[2] == "success":
                    total_success += 1
                else:
                    total_failed += 1
    else:
        # Optimized tile-based processing
        for target in config.bands:
            logger.info(f"Processing target: {target}")
            
            # Group sources by tile
            tile_groups = query_manager.group_sources_by_tile(sources, [target])
            
            logger.info(f"SIA queries made: {query_manager.query_count}")
            logger.info(f"Processing {len(tile_groups)} tiles with {config.max_workers} workers")
            
            # Process tiles in parallel
            tile_items = list(tile_groups.items())
            
            with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
                future_to_tile = {
                    executor.submit(
                        process_tile_batch, 
                        tile_id, tile_sources, target, config, writers, manifest
                    ): tile_id 
                    for tile_id, tile_sources in tile_items
                }
                
                for future in as_completed(future_to_tile):
                    tile_id = future_to_tile[future]
                    try:
                        results = future.result()
                        for source_id, target_name, status in results:
                            if status == "success":
                                total_success += 1
                            else:
                                total_failed += 1
                    except Exception as e:
                        logger.error(f"Tile {tile_id} failed: {e}")
                        total_failed += len(tile_groups.get(tile_id, []))

    # Flush all writers and manifest
    for writer in writers.values():
        writer.close()
    manifest.close()

    elapsed = time.time() - start_time
    logger.info(f"Cutout extraction complete in {elapsed:.1f}s")
    logger.info(f"Success: {total_success}, Failed: {total_failed}")
    logger.info(f"Total SIA queries: {query_manager.query_count}")
    
    # Performance summary
    if total_success > 0:
        rate = total_success / elapsed
        logger.info(f"Throughput: {rate:.1f} cutouts/second")
        
        # Estimate for 1M sources
        estimated_1m = 1_000_000 / rate / 3600
        logger.info(f"Estimated time for 1M sources: {estimated_1m:.1f} hours")


if __name__ == "__main__":
    main()
