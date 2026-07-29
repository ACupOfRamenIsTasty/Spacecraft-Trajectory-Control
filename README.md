# Spacecraft-Trajectory-Control

## Setup
1. Install Python
2. Create a virtual environment
```
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install PyQt5
```
3. Install dependencies
```
pip install -r requirements.txt
```
4. Run main.py

## System Dynamics
The main code simulates dynamics of position and velocity (integrate dynamics)
dt = 60 seconds
The control inputs are the acclerations in the two directions in the plane

### Physics and constants
- Earth: 0,0
- Moon: x_m, y_m (updates over time t based on orbital angular velocity)

### Initial conditions
Evaluated by main.py
- Parking orbit altitude: [400, 600] km above Earth
- Initial position angle: [-140, -110] deg
- Initial velocity magnitude: [9, 12] km/s

## Constraints and Success Criteria

### Target Dest
- Must reach less than 6500 km from Moon's surface: [d_m - R_m < 6500]

### Fuel Limits
- Consumption proportional to commanded control acceleration magnitude
- ACCEL_FUEL_CONST = 5e-2
- TOTAL_FUEL = 1

### Time Limit
- 10 days

## Implementation
- Modify controller.py's a_x and a_y