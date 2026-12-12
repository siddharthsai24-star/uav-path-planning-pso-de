"""Launch the interactive UAV Mission Simulation in the default web browser."""
from pathlib import Path
import webbrowser

sim_file = Path(__file__).resolve().parent / "simulation.html"
webbrowser.open(sim_file.as_uri())
print(f"Opened {sim_file} in your default browser.")
