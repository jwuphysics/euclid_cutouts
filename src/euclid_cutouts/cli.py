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

def process_source(source, band, config, query_manager, writers, manifest):
    # Try to get id from row, fallback to table index if available, else use coordinates
    source_id = source.get('id')
    if source_id is None:
        if hasattr(source, 'index'):
            source_id = str(source.index)
        else:
            source_id = f"{source['ra']}_{source['dec']}"
    
    ra, dec = source['ra'], source['dec']
    
    if config.resume and manifest.is_processed(source_id, band):
        return (source_id, band, "skipped_resume")

    coords = SkyCoord(ra, dec, unit='deg')
    
    # Get tiles
    tile_table = query_manager.query_tiles(coords)
    if len(tile_table) == 0:
        manifest.log(source_id, ra, dec, band, "no_coverage")
        return (source_id, band, "no_coverage")

    urls = query_manager.get_urls_for_bands(tile_table, [band])
    if band not in urls:
        manifest.log(source_id, ra, dec, band, "no_band_coverage")
        return (source_id, band, "no_band_coverage")

    url = urls[band]
    tile_id = tile_table[0].get('obs_id', 'unknown') # or some other unique tile ID
    
    # Wait a bit for rate limiting
    if config.request_delay > 0:
        time.sleep(config.request_delay)

    # Extract
    size_pix = config.get_pixel_size(band)
    image = extract_cutout(url, coords, size_pix, band)
    
    if image is None:
        manifest.log(source_id, ra, dec, band, "failed_extraction", tile_id=tile_id)
        return (source_id, band, "failed_extraction")

    # Write
    writers[band].append(image, ra, dec, source_id, tile_id)
    manifest.log(source_id, ra, dec, band, "success", tile_id=tile_id)
    
    return (source_id, band, "success")

def main():
    parser = argparse.ArgumentParser(description="Euclid Q1 MER Cutout Downloader")
    parser.add_argument("--catalog", required=True, help="Path to input catalog (FITS/CSV)")
    parser.add_argument("--output-dir", default=".", help="Output directory")
    parser.add_argument("--bands", nargs="+", default=["VIS"], help="Bands to download (VIS, NISP_Y, NISP_J, NISP_H)")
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
    
    writers = {}
    for band in config.bands:
        out_path = os.path.join(config.output_dir, f"cutouts_{band}.h5")
        shape = (config.get_pixel_size(band), config.get_pixel_size(band))
        writers[band] = HDF5Writer(out_path, band, shape, asdict(config))

    # Process in parallel
    tasks = []
    for source in catalog:
        for band in config.bands:
            tasks.append((source, band))

    logger.info(f"Starting download of {len(tasks)} cutouts using {config.max_workers} workers")
    
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        future_to_task = {executor.submit(process_source, s, b, config, query_manager, writers, manifest): (s, b) for s, b in tasks}
        
        for future in as_completed(future_to_task):
            res = future.result()
            logger.debug(f"Finished: {res}")

    logger.info("Cutout extraction complete.")

if __name__ == "__main__":
    main()
