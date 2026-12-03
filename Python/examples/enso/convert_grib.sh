#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

# --- Help Menu / Argument Validation ---
if [ "$#" -ne 2 ]; then
    echo "Usage: $0 <input_directory> <output_directory>"
    echo "Example: $0 ./grib_files ./nc_output"
    exit 1
fi

# Assign arguments to variables
INPUT_DIR="$1"
OUTPUT_DIR="$2"

# Check if input directory exists
if [ ! -d "$INPUT_DIR" ]; then
    echo "Error: Input directory '$INPUT_DIR' does not exist." >&2
    exit 1
fi

# Create the output directory if it doesn't exist
mkdir -p "$OUTPUT_DIR"

echo "Starting compressed conversion of GRIB files..."
echo "Input Directory:  $INPUT_DIR"
echo "Output Directory: $OUTPUT_DIR"
echo "------------------------------------------------"

# Counter for tracking progress
count=0

# Loop through both .grib and .grib2 extensions (case-insensitive)
shopt -s nullglob nocaseglob
for grib_file in "$INPUT_DIR"/*.grib "$INPUT_DIR"/*.grib2; do
    
    # Get just the file name without the path
    base_name=$(basename "$grib_file")
    
    # Strip the extension to get the raw file name
    file_no_ext="${base_name%.*}"
    
    # Define the final output path
    output_nc="$OUTPUT_DIR/${file_no_ext}.nc"
    
    echo "Processing: $base_name"
    
    # -k 3 bypasses the size limit by creating a NetCDF-4 file
    # -d 1 adds fast, efficient deflate compression to save storage space
    if grib_to_netcdf -k 3 -d 1 -D NC_FLOAT -o "$output_nc" "$grib_file"; then
        ((count++))
        echo "Successfully converted (Compressed) -> $(basename "$output_nc")"
    else
        echo "Error: Failed to convert $base_name" >&2
    fi
    echo "------------------------------------------------"
done

echo "Conversion process finished!"
echo "Total files successfully converted: $count"

