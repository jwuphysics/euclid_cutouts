# euclid_cutouts Package Design

This document describes the internal design of the cutout extraction pipeline. The architecture is motivated by two constraints: IRSA serves large FITS mosaics (over 1 GB each) that cannot be downloaded in full, and processing millions of sources requires careful attention to I/O efficiency.

## Tile-Based Processing

The central optimization is grouping sources by the tiles that cover them before extraction begins. Euclid mosaics are organized as tiles on the sky. Multiple galaxies often fall within the same tile, particularly in dense survey fields. Rather than querying IRSA and opening a remote FITS file independently for each source, the pipeline first determines which sources share a common tile and then processes them together.

The `ImageQueryManager` class in `query.py` implements this grouping. When given a list of source coordinates, it divides the sky into a coarse grid (0.5 degrees by default) and issues one SIA query per grid cell. The results are cached so that nearby sources do not trigger redundant network requests. The `group_sources_by_tile` method returns a mapping from tile identifiers to the list of sources that fall within each tile.

Once sources are grouped, the `extract_cutouts_from_tile` function in `cutout.py` opens the remote FITS file once and extracts cutouts for all sources on that tile in a single pass. This amortizes the cost of establishing an HTTP connection and parsing the WCS header across many cutouts.

## Buffered HDF5 Output

Writing cutouts to disk one at a time is inefficient because HDF5 datasets must be resized for each append. The `HDF5Writer` class in `io.py` addresses this by accumulating cutouts in an in-memory buffer. When the buffer reaches a configurable size (1000 by default), the writer resizes the dataset once and writes all buffered data in a single operation. This reduces the number of file modifications from N to approximately N divided by the buffer size.

The output datasets use chunked storage with gzip compression. Chunking allows efficient appends without rewriting the entire file, and compression typically reduces file size by a factor of two or more for floating-point image data. The shuffle filter is enabled to improve compression ratios for correlated pixel values.

## Parallel Execution

The CLI uses Python's `ThreadPoolExecutor` to process multiple tiles concurrently. Each worker thread handles one tile at a time, extracting all cutouts for sources on that tile and writing them to the shared HDF5 buffer. The buffer and manifest logger are protected by locks to ensure thread safety.

The default configuration uses four worker threads. Increasing this number can improve throughput on fast connections, though the limiting factor is often the remote FITS access rather than local processing. A configurable delay between tile accesses prevents overwhelming the archive.

## Module Structure

The package is organized into focused modules. The `config.py` module defines a dataclass for configuration parameters and handles pixel scale conversions between bands. The `catalog.py` module loads input catalogs and normalizes column names. The `query.py` module interfaces with IRSA SIA services and manages tile caching. The `cutout.py` module handles WCS coordinate transforms and pixel extraction. The `io.py` module provides buffered writers for HDF5 output and CSV manifest logging. The `cli.py` module assembles these components into the command line interface.

## Rate Limiting and Resume

The tool respects IRSA fair use guidelines by inserting a configurable delay between FITS file accesses. The default delay of 50 milliseconds per tile is conservative; users may reduce this for faster processing if their usage patterns are compatible with archive policies.

Resume functionality is implemented through the manifest file. Before processing, the CLI checks which source and band combinations have already succeeded and skips them. This allows interrupted runs to continue without re-downloading completed cutouts. Sources that previously failed are retried, as failures may be transient.

## Extending the Pipeline

The async I/O optimization described in the implementation plan remains available as a future enhancement. The current architecture uses synchronous HTTP through fsspec, which limits concurrency to the number of worker threads. Migrating to asynchronous file access with aiohttp would allow higher concurrency with fewer threads, potentially improving throughput for very large catalogs. The tile-based grouping and buffered writes implemented here provide the foundation for that enhancement.
