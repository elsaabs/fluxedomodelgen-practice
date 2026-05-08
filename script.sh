#!/bin/ksh


#PBS -o /dev/null
#PBS -m a
#PBS -j oe
#PBS -q mediump
#PBS -l nodes=1:ppn=4

# Move to the directory from which the job was submitted
cd $PBS_O_WORKDIR

# Redirect stdout and stderr manually
exec > xlog_${PBS_JOBID}.log 2>&1

# Load modules (use ksh syntax)
source /usr/share/Modules/init/ksh
module load python/3.9
source ~/mimenv_obelix/bin/activate

# Print job ID (for verification)
echo "Running job with ID: $PBS_JOBID"

# Run your script
tvmicr_base=0.0002 tvmick_base=0.0001 python xav_scan.py output_20250324_01 4