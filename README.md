# Sentinel-1 SAR Urban Flood Clipping

Automated Python geospatial workflow for processing Sentinel-1 Synthetic Aperture Radar (SAR) flood extent products and clipping them to urban administrative boundaries.

## Overview
- SAR Flood Mask Processing: reads and validates georeferenced Sentinel-1 flood rasters and vectors.
- Urban Spatial Clipping: aligns coordinate reference systems (CRS) and clips flood extents to city-level boundaries.
- Reproducible Outputs: exports clean, analysis-ready spatial layers for urban flood exposure assessment.

## Usage
Install dependencies and run the script inside your geospatial Python environment:

    pip install -r requirements.txt
    python s1_flood_city_clip.py
