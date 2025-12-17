# Python interpreter
PYTHON = python3

# Virtual environment directory
VENV = venv

# Source files
SOURCES = train.py predict.py data_splitter.py

# Default target
all: install

# Create virtual environment and install dependencies
install:
	@echo "Setting up virtual environment..."
	$(PYTHON) -m venv $(VENV)
	@echo "Installing dependencies..."
	./$(VENV)/bin/pip install --upgrade pip
	./$(VENV)/bin/pip install -r requirements.txt
	@echo "Installation complete!"
	@echo "To activate the virtual environment, run: source $(VENV)/bin/activate"

# Clean up generated files
clean:
	@echo "Cleaning up..."
	rm -rf $(VENV)
	rm -f *.pyc
	rm -rf __pycache__
	rm -f ./data/data_training.csv ./data/data_validation.csv
	rm -f ./data/saved_model.npy
	rm -f ./data/predictions.csv
	@echo "Clean complete!"

.PHONY: all install clean split train predict run test help
