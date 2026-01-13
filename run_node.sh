#!/bin/bash
# Helper script to run nodes with proper environment

# Get script directory
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Activate venv
source "$DIR/venv/bin/activate"

# Set Python paths
export PYTHONPATH=/opt/ros/jazzy/lib/python3.12/site-packages:$PYTHONPATH
export PYTHONPATH=$DIR:$PYTHONPATH

# Run the node
python "$@"
