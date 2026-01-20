# Euclid Cutout Downloader

This tool provides a command line interface for downloading image cutouts from Euclid Q1 MER mosaics. It is designed to handle large galaxy catalogs by extracting small rectangular regions from remote FITS files without downloading the complete dataset. The tool queries IRSA Simple Image Access services to identify relevant tiles and uses remote file access to retrieve pixel data.

The implementation is optimized for processing millions of sources by grouping queries and cutout extractions by tile. Instead of opening each FITS file once per source, the code clusters sources by their covering tiles and extracts all cutouts from each tile in a single pass. This approach reduces both network overhead and disk I/O substantially when compared to naive per-source processing.

## Installation

The package requires uv for dependency management. Navigate to the project directory and run uv sync to prepare the environment. This command installs all required libraries including astropy, astroquery, and h5py.

```bash
uv sync
```

## Usage

Run the downloader by providing a path to an astronomical catalog. The catalog must contain RA and Dec columns in degrees. Specify the desired bands and output directory as shown in the example below.

```bash
uv run python -m euclid_cutouts \
  --catalog sources.csv \
  --output-dir cutouts \
  --bands VIS NISP \
  --size 128
```

For large catalogs where minimizing disk writes is important, increase the HDF5 buffer size. The buffer accumulates cutouts in memory before writing to disk, reducing the number of file resize operations.

```bash
uv run python -m euclid_cutouts \
  --catalog large_catalog.fits \
  --output-dir cutouts \
  --bands VIS \
  --hdf5-buffer 5000
```

## Command Line Parameters

The catalog parameter accepts FITS or CSV tables containing coordinates. Use the bands parameter to select targets. You can specify "VIS" for the visible band, "NISP" for the grouped Near-Infrared bands (Y, J, H), or individual bands like "NISP_Y". The size parameter sets the cutout dimensions and defaults to 128 pixels. You can change the units of the size parameter to arcsec or arcmin using the size-unit flag.

The workers parameter controls the number of tiles processed simultaneously. A delay parameter is available to pace requests to the archive. The hdf5-buffer parameter controls how many cutouts are accumulated in memory before flushing to disk; larger values reduce I/O overhead at the cost of memory usage. The system enables a resume mode by default which checks a manifest file to skip sources that were successfully downloaded in previous runs.

A legacy-mode flag is available to revert to per-source processing for debugging purposes. This mode is substantially slower and should only be used when investigating extraction failures for individual sources.

## Data Format

Output images are stored in HDF5 files separated by target. 
- `cutouts_VIS.h5`: Contains single-channel images with shape `(N, H, W)`.
- `cutouts_NISP.h5`: Contains 3-channel stacked images (Y, J, H) with shape `(N, 3, H, W)`.

Each file contains datasets for the image pixels as well as associated metadata including coordinates, catalog IDs, and Euclid tile identifiers. The datasets use chunked storage with gzip compression to reduce file size and support efficient appends. This format is optimized for direct ingestion into machine learning frameworks.

## Manifest

A CSV manifest file is generated in the output directory to document every attempted extraction. Each row contains the source ID, coordinates, band, extraction status, tile ID, pixel size, and any error message. The `size_pix` column records the actual cutout dimensions, which is useful when sizes are specified in angular units since the resulting pixel dimensions vary by band (VIS at 0.1 arcsec/pixel vs NISP at 0.3 arcsec/pixel).

## Reordering Cutouts

Tile-based processing writes cutouts in the order tiles are completed, not the original catalog order.To match the input catalog order, use the reorder utility after downloading:

```python
from euclid_cutouts.io import reorder_hdf5_from_catalog

reorder_hdf5_from_catalog("cutouts/cutouts_VIS.h5", "sources.csv")
```

This rewrites the file in place so row indices correspond to catalog row indices. For large files, the operation is performed in chunks to limit memory usage.

## Performance

The tile-based processing strategy substantially improves throughput for clustered sources. Galaxies in survey fields tend to concentrate in regions covered by relatively few tiles. By grouping sources and processing tile by tile, the number of SIA queries and FITS file opens scales with the number of distinct tiles rather than the number of sources. For typical galaxy catalogs with hundreds or thousands of sources per tile, this reduces processing time from days to hours.

The HDF5 buffering further reduces I/O overhead. Instead of resizing the output file for each cutout, the writer accumulates data and performs batch writes. With a buffer size of 1000, this reduces file resize operations by three orders of magnitude.
