FROM python:3.9-slim

WORKDIR /app

# Install system dependencies for cv2
RUN apt-get update && apt-get install -y libgl1 libglib2.0-0

# Copy requirements and install
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files (app.py, feature_extractor.py, models/, templates/)
COPY . .

# Expose the Flask port
EXPOSE 5000

# Start the application
CMD ["python", "app.py"]