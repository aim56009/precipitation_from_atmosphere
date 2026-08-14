#!/bin/bash
# ---------------------------------------------------------------------------
# ESM preprocessing for the circulation variables
#
# Run once per variable.
#
# The statistics below are not computed from the ESM data. They are
# the ERA5 values produced by preprocess_era5_circulation.sh for the same
# variable.
#
# Regrid ESM to the 1x1 degree target grid first:
#   cdo remapbil,grid_1deg.txt raw.nc in.nc
#
#   in.nc   ESM field on the 1x1 degree grid
#   out.nc  rescaled to [-1, 1]
# ---------------------------------------------------------------------------

input_file="in.nc"
output_file="out.nc"
temp_file_input="temp_processing_input.nc"
temp_file_output="temp_processing_output.nc"

# ERA5 statistics for the same variable - see preprocess_era5_circulation.sh.
mean_val=   # <- insert the ERA5 value, see preprocess_era5_circulation.sh
std_val=    # <- insert the ERA5 value, see preprocess_era5_circulation.sh
min_val=    # <- insert the ERA5 value, see preprocess_era5_circulation.sh
max_val=    # <- insert the ERA5 value, see preprocess_era5_circulation.sh


echo "Using ERA5 statistics:"
echo "  Mean: $mean_val"
echo "  Standard deviation: $std_val"
echo "  Minimum: $min_val"
echo "  Maximum: $max_val"

max_diff=$(echo "$max_val - $min_val" | bc)
echo "  Range (max - min): $max_diff"

# Standardise with the ERA5 statistics
cdo -L subc,$mean_val $input_file $temp_file_output
cdo -L divc,$std_val $temp_file_output $temp_file_input

# Rescale to [-1, 1]
cdo subc,$min_val $temp_file_input $temp_file_output
cdo divc,$max_diff $temp_file_output $temp_file_input
cdo mulc,2 $temp_file_input $temp_file_output
cdo subc,1 $temp_file_output $output_file

rm -f $temp_file_input $temp_file_output

echo "Done. Output written to $output_file"
