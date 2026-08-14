#!/bin/bash
# ---------------------------------------------------------------------------
# ESM precipitation preprocessing 
#
# The statistics below are not computed from the ESM data. They are
# the ERA5 values produced by preprocess_era5_pr.sh. 
#
# Regrid to the 1x1 degree target grid first:
#   cdo remapbil,grid_1deg.txt raw.nc in.nc
#
#   in.nc   ESM precipitation on the 1x1 degree grid [kg m-2 s-1]
#   out.nc  log-transformed and rescaled to [-1, 1]
# ---------------------------------------------------------------------------

input_file="in.nc"
output_file="out.nc"
temp_file_input="temp_processing_input.nc"
temp_file_output="temp_processing_output.nc"

# ERA5 statistics (1 degree precipitation) - see preprocess_era5_pr.sh
mean_val=0.3546478748
std_val=0.3889083266
min_val=-0.9120049477
max_val=6.439759254

echo "Using ERA5 statistics:"
echo "  Mean: $mean_val"
echo "  Standard deviation: $std_val"
echo "  Minimum: $min_val"
echo "  Maximum: $max_val"

max_diff=$(echo "$max_val - $min_val" | bc)
echo "  Range (max - min): $max_diff"

# Convert precipitation flux from kg m-2 s-1 to mm/day
cdo -L mulc,86400 $input_file $temp_file_input

# Add 1 mm/day, then apply log10
cdo addc,1 $temp_file_input $temp_file_output
cdo log10 $temp_file_output $temp_file_input

# Standardise with the ERA5 statistics
cdo -L subc,$mean_val $temp_file_input $temp_file_output
cdo -L divc,$std_val $temp_file_output $temp_file_input

# Rescale to [-1, 1]
cdo subc,$min_val $temp_file_input $temp_file_output
cdo divc,$max_diff $temp_file_output $temp_file_input
cdo mulc,2 $temp_file_input $temp_file_output
cdo subc,1 $temp_file_output $output_file

rm -f $temp_file_input $temp_file_output

echo "Done. Output written to $output_file"
