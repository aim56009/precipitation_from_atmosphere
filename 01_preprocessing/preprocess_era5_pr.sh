#!/bin/bash
# ---------------------------------------------------------------------------
# ERA5 precipitation preprocessing.
#
# Computes the normalisation statistics (mean, std, min, max) from the data
# itself and writes them to stdout. These values are reused by
# preprocess_esm_pr.sh and by src/dataloader_sr_global.py.
#
#   in.nc   raw ERA5 total precipitation [m]
#   out.nc  log-transformed and rescaled to [-1, 1]
# ---------------------------------------------------------------------------

input_file="in.nc"
output_file="out.nc"
temp_file_input="temp_processing_input.nc"
temp_file_output="temp_processing_output.nc"
temp_file_3="temp_processing_3.nc"

# Convert total precipitation from m to mm/day
cdo -L mulc,1000 $input_file $temp_file_input

# Add 1 mm/day, then apply log10
cdo addc,1 $temp_file_input $temp_file_output
cdo log10 $temp_file_output $temp_file_input

# Spatial and temporal mean
cdo -L timmean -fldmean $temp_file_input mean.nc
mean_val=$(cdo output mean.nc)
mean_val=`echo ${mean_val} | sed 's/ //g'`
echo "Mean: $mean_val"

# Standard deviation: sqrt( mean( (x - mean)^2 ) )
cdo -L subc,$mean_val $temp_file_input $temp_file_output
cdo -L sqr $temp_file_output $temp_file_3
cdo -L fldmean -timmean $temp_file_3 $temp_file_output
cdo -L sqrt $temp_file_output std.nc
std_val=$(cdo output std.nc)
std_val=`echo ${std_val} | sed 's/ //g'`
echo "Standard deviation: $std_val"

# Standardise
cdo -L subc,$mean_val $temp_file_input $temp_file_output
cdo -L divc,$std_val $temp_file_output $temp_file_input

# Global minimum and maximum of the standardised field
cdo timmin $temp_file_input min.nc
cdo fldmin min.nc totalmin.nc
min_val=$(cdo output totalmin.nc)
min_val=`echo ${min_val} | sed 's/ //g'`
echo "Minimum: $min_val"

cdo timmax $temp_file_input max.nc
cdo fldmax max.nc totalmax.nc
max_val=$(cdo output totalmax.nc)
max_val=`echo ${max_val} | sed 's/ //g'`
echo "Maximum: $max_val"

max_diff=$(echo "$max_val - $min_val" | bc)
echo "Range (max - min): $max_diff"

# Rescale to [-1, 1]
cdo subc,$min_val $temp_file_input $temp_file_output
cdo divc,$max_diff $temp_file_output $temp_file_input
cdo mulc,2 $temp_file_input $temp_file_output
cdo subc,1 $temp_file_output $output_file

rm -f $temp_file_input $temp_file_output $temp_file_3

echo "Done. Output written to $output_file"