#!/bin/bash
# Audio Recorder & Transcriber Pro - Linux/macOS Launcher
# This script activates the conda environment and starts the application

# ========================================
# CONFIGURATION
# ========================================
# Set to "true" to run in background (terminal closes after launch)
# Set to "false" to keep terminal window open
PROCESS_IN_BACKGROUND=false
# ========================================

echo "========================================"
echo " Audio Recorder & Transcriber Pro"
echo "========================================"
echo ""

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Function to find and source conda
find_and_init_conda() {
    # Try common conda installation locations
    local conda_locations=(
        "$HOME/anaconda3"
        "$HOME/miniconda3"
        "/opt/anaconda3"
        "/opt/miniconda3"
        "$HOME/opt/anaconda3"
        "$HOME/opt/miniconda3"
    )

    # First, try to use conda from PATH
    if command -v conda &> /dev/null; then
        echo "Found conda in PATH..."
        # Initialize conda for bash
        eval "$(conda shell.bash hook)"
        return 0
    fi

    # Try to find conda.sh in common locations
    for location in "${conda_locations[@]}"; do
        if [ -f "$location/etc/profile.d/conda.sh" ]; then
            echo "Found conda at: $location"
            source "$location/etc/profile.d/conda.sh"
            return 0
        fi
    done

    return 1
}

# Initialize conda
if ! find_and_init_conda; then
    echo "ERROR: Could not find conda installation!"
    echo "Please make sure Anaconda or Miniconda is installed."
    echo ""
    read -p "Press Enter to exit..."
    exit 1
fi

echo ""
echo "Activating conda environment: speech"
echo "Current directory: $PWD"
echo ""

# Activate the speech environment
conda activate speech

# Check if activation was successful
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to activate conda environment 'speech'"
    echo "Please make sure the environment exists: conda env list"
    echo ""
    read -p "Press Enter to exit..."
    exit 1
fi

# Check if Python is available
if ! command -v python &> /dev/null; then
    echo "ERROR: Python not found! Conda environment might not be activated correctly."
    echo ""
    read -p "Press Enter to exit..."
    exit 1
fi

echo "Python version: $(python --version)"
echo "Starting Audio Recorder..."
echo ""

# Run the application based on configuration
if [ "$PROCESS_IN_BACKGROUND" = "true" ]; then
    echo "Running in background mode (terminal will close)..."
    echo ""
    python audio_recorder_modern.py &
else
    echo "Running with terminal window..."
    echo ""
    python audio_recorder_modern.py

    # Capture exit code
    EXIT_CODE=$?

    # Keep terminal open if there was an error
    if [ $EXIT_CODE -ne 0 ]; then
        echo ""
        echo "ERROR: Application exited with error code: $EXIT_CODE"
        echo ""
    fi

    read -p "Press Enter to exit..."
fi
