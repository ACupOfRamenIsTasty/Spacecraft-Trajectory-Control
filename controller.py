import numpy as np
import matplotlib.pyplot as plt

def compute_control_action(x, y, vx, vy, xe, ye, xm, ym, fuel_used, TOTAL_FUEL, ACCEL_FUEL_CONST, moon_reached, physics_constants):
    # implement your controller within this function without changing the function signature
    # below is a dummy example (no control, open loop, zero accelerations) showing what values to return and their format
    a_x = 0.0
    a_y = 0.0
    return a_x, a_y