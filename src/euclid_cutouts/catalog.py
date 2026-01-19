from astropy.table import Table
import os

def load_catalog(path: str) -> Table:
    """Load a catalog from a file (FITS, CSV, etc.) using Astropy Tables."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Catalog file not found: {path}")
    
    try:
        table = Table.read(path)
    except Exception as e:
        # Try a specific format if auto-detection fails
        if path.endswith('.csv'):
            table = Table.read(path, format='ascii.csv')
        else:
            raise ValueError(f"Failed to read catalog {path}: {e}")

    # Standardize column names to lowercase
    for col in table.colnames:
        table.rename_column(col, col.lower())

    # Validate required columns
    required = {'ra', 'dec'}
    missing = required - set(table.colnames)
    if missing:
        raise ValueError(f"Catalog missing required columns: {missing}")

    return table
