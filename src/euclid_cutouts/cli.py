import numpy as np
import argparse
import logging
import sys
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
import time
from dataclasses import asdict

from astropy.coordinates import SkyCoord
from astropy import units as u

from .config import CutoutConfig
from .catalog import load_catalog
from .query import ImageQueryManager
from .cutout import extract_cutout
from .io import HDF5Writer, ManifestLogger

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def process_source(source, target_name, config, query_manager, writers, manifest):
    # Try to get id from row, fallback to table index if available, else use coordinates
    source_id = source.get('id')
    if source_id is None:
        if hasattr(source, 'index'):
            source_id = str(source.index)
        else:
            source_id = f"{source['ra']}_{source['dec']}"
    
    ra, dec = source['ra'], source['dec']
    coords = SkyCoord(ra, dec, unit='deg')
    
    # 1. Determine which bands constitute this target
    if target_name == "NISP":
        sub_bands = ["NISP_Y", "NISP_J", "NISP_H"]
        ref_band = "NISP_Y" # used for pixel scale calculation
    else:
        # Assume generic band
        sub_bands = [target_name]
        ref_band = target_name
        
    if config.resume and manifest.is_processed(source_id, target_name):
        return (source_id, target_name, "skipped_resume")

    # 2. Query for ALL required sub-bands
    tile_table = query_manager.query_tiles(coords)
    if len(tile_table) == 0:
        manifest.log(source_id, ra, dec, target_name, "no_coverage")
        return (source_id, target_name, "no_coverage")

    urls_and_ids = query_manager.get_urls_for_bands(tile_table, sub_bands)
    
    # Check coverage
    missing_bands = [b for b in sub_bands if b not in urls_and_ids]
    if missing_bands:
        manifest.log(source_id, ra, dec, target_name, "partial_coverage_missing_" + "_".join(missing_bands))
        return (source_id, target_name, "partial_coverage")

    # 3. Extract all images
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
            manifest.log(source_id, ra, dec, target_name, f"failed_extraction_{b}", tile_id=tid)
            return (source_id, target_name, f"failed_extraction_{b}")
            
        images.append(img)
    
    # 4. Stack if necessary
    if target_name == "NISP":
        final_image = np.array(images) # Shape (3, H, W)
    else:
        final_image = images[0] # Shape (H, W) for VIS
        
    primary_tile_id = tile_ids_found[0]

    # Write
    writers[target_name].append(final_image, ra, dec, source_id, primary_tile_id)
    manifest.log(source_id, ra, dec, target_name, "success", tile_id=primary_tile_id)
    
    return (source_id, target_name, "success")

def main():
    parser = argparse.ArgumentParser(description="Euclid Q1 MER Cutout Downloader")
    parser.add_argument("--catalog", required=True, help="Path to input catalog (FITS/CSV)")
    parser.add_argument("--output-dir", default=".", help="Output directory")
    parser.add_argument("--bands", nargs="+", default=["VIS"], help="Targets to download: VIS, NISP (groups Y,J,H), or specific bands")
    parser.add_argument("--size", type=float, default=128, help="Cutout size")
    parser.add_argument("--size-unit", choices=["pixels", "arcsec", "arcmin"], default="pixels", help="Units for size")
    parser.add_argument("--workers", type=int, default=4, help="Number of parallel workers")
    parser.add_argument("--delay", type=float, default=0.1, help="Delay between requests")
    parser.add_argument("--manifest", default="manifest.csv", help="Path to manifest file")
    parser.add_argument("--no-resume", action="store_false", dest="resume", help="Disable resume")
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
        resume=args.resume
    )

    # Load catalog
    logger.info(f"Loading catalog from {args.catalog}")
    catalog = load_catalog(args.catalog)
    logger.info(f"Loaded {len(catalog)} sources")

    # Initialize Managers
    query_manager = ImageQueryManager()
    manifest = ManifestLogger(config.manifest_path)
    
    # Initialize Writers based on 'Target' logic
    writers = {}
    
    for target in config.bands:
        out_path = os.path.join(config.output_dir, f"cutouts_{target}.h5")
        
        # Determine shape
        if target == "NISP":
            # Reference band for pixel size (assume square)
            pix_size = config.get_pixel_size("NISP_Y")
            # NISP stack is (3, H, W)
            shape = (3, pix_size, pix_size)
        else:
            pix_size = config.get_pixel_size(target)
            shape = (pix_size, pix_size)
            
        writers[target] = HDF5Writer(out_path, target, shape, asdict(config))

    # Process in parallel
    tasks = []
    for source in catalog:
        for target in config.bands:
            tasks.append((source, target))

    logger.info(f"Starting download of {len(tasks)} targets using {config.max_workers} workers")
    
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        future_to_task = {executor.submit(process_source, s, t, config, query_manager, writers, manifest): (s, t) for s, t in tasks}
        
        for future in as_completed(future_to_task):
            res = future.result()
            logger.debug(f"Finished: {res}")

    logger.info("Cutout extraction complete.")

if __name__ == "__main__":
    main()
