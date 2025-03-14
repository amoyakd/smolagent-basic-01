#!/bin/bash

# Create a virtual environment if it doesn't exist
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python -m venv venv
fi

# Activate the virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

echo "Installation complete!"
echo "To activate the environment, run: source venv/bin/activate"
echo "To run the examples, make sure LM Studio is running with a model loaded."
echo "Then run: python test_lm_studio_connection.py" 