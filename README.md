# Euclid Cutout Downloader

This tool provides a command line interface for downloading image cutouts from Euclid Q1 MER mosaics. It is designed to handle large galaxy catalogs by extracting small rectangular regions from remote FITS files without downloading the complete dataset. The tool queries IRSA Simple Image Access services to identify relevant tiles and uses remote file access to retrieve pixel data.

## Installation

The package requires uv for dependency management. Navigate to the project directory and run uv sync to prepare the environment. This command installs all required libraries including astropy, astroquery, and h5py.

```bash
uv sync
```

## Basic Usage

Run the downloader by providing a path to an astronomical catalog. The catalog must contain RA and Dec columns in decimal degrees. Specify the desired bands and output directory as shown in the example below.

```bash
uv run python -m euclid_cutouts.cli --catalog sources.csv --bands VIS NISP_Y --output-dir ./results
```

## Command Line Parameters

The catalog parameter accepts FITS or CSV tables containing coordinates. Use the bands parameter to select from VIS, NISP_Y, NISP_J, or NISP_H. The size parameter sets the cutout dimensions and defaults to 128 pixels. You can change the units of the size parameter to arcsec or arcmin using the size-unit flag. The workers parameter controls the number of simultaneous downloads. A delay parameter is available to pace requests to the archive. The system enables a resume mode by default which checks a manifest file to skip sources that were successfully downloaded in previous runs.

## Data Format

Output images are stored in HDF5 files separated by band. Each file contains datasets for the image pixels as well as associated metadata including coordinates, catalog IDs, and Euclid tile identifiers. This format is optimized for direct ingestion into machine learning frameworks. A CSV manifest file is generated in the output directory to document the status of every attempted extraction.

## Implementation and Verification

The code leverages fsspec for efficient remote access to FITS sections. This design reduces network overhead by orders of magnitude compared to downloading full mosaics. Software correctness is maintained through a suite of unit tests that verify coordinate transformations and file writing logic. Integration tests automated with pytest ensure that the connection to IRSA services remains functional and that the remote extraction logic produces valid image arrays.
