# Parallel line detection

Lane detection for my PWP robot car. It finds the left and right tape lines with OpenCV, draws the center line, and returns a steering value.

- `main_parallel.py`: reads the camera and streams the raw and processed video with Flask
- `processing_parallel.py`: the image processing
- `old_...`: my earlier versions
- `experiments/`: tests from March to May 2026, uploaded later
  - `optimization.py`: PID controller for steering
  - `trash_*.py`: different ways I tried to detect trash on the road
