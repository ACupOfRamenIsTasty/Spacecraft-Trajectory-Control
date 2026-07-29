# this script is meant to be used only to test your controller and must not be changed
# your controller will be tested using this main.py script
# implement your controller in `controller.py`
import numpy as np
import matplotlib.pyplot as plt
from controller import compute_control_action

VIEW_PLOT = False

# physics constants
G = 6.6743e-20 # km^3 / (kg s^2)
M_E = 5.972e24 # Earth mass (kg)
M_M = 7.348e22 # Moon mass (kg)
D_EM = 384400.0 # Earth-Moon distance (km)
R_E = 6371.0 # Earth radius (km)
R_M = 1737.1 # Moon radius (km)
OMEGA_M = np.sqrt(G * (M_E + M_M) / D_EM**3) # Orbital angular velocity
physics_constants = dict(((k, eval(k)) for k in ('G', 'M_E', 'M_M', 'D_EM', 'R_E', 'R_M', 'OMEGA_M')))

# initial conditions [min, max]
parking_orbit_lims = [R_E + 400.0, R_E + 600.0]
theta0_lims = [np.radians(-140), np.radians(-110)]
v0_mag_lims = [9.0, 12.0]

# use the following for debugging a specific test case
# for parking_orbit in [6971.0]:
#    for theta0 in [-2.0943951023931953]:
#        for v0_mag in [12.0]:
for parking_orbit in np.linspace(parking_orbit_lims[0], parking_orbit_lims[1], 4):
    for theta0 in np.linspace(theta0_lims[0], theta0_lims[1], 4):
        for v0_mag in np.linspace(v0_mag_lims[0], v0_mag_lims[1], 4):
            print(f"---------------------------\nInitial conditions:\n\tParking orbit: {parking_orbit}\n\tTheta: {theta0}\n\tVelocity: {v0_mag}")
            
            x, y = parking_orbit * np.cos(theta0), parking_orbit * np.sin(theta0)
            vx, vy = -v0_mag * np.sin(theta0), v0_mag * np.cos(theta0) # tangential

            # simulation parameters
            dt = 60 # time step (s)
            t = 0

            # control parameters and initial conditions
            ACCEL_FUEL_CONST = 5e-2
            TOTAL_FUEL = 1
            fuel_used = 0.0
            moon_reached = False

            # plots
            if VIEW_PLOT:
                plt.style.use('dark_background')
                fig, (ax1, ax2, ax3) = plt.subplots(3, 1, gridspec_kw={'height_ratios': [3, 1, 1]}, figsize=(10, 10))
                plt.get_current_fig_manager().window.move(800, 0)

                # top plot: orbits
                ax1.set_xlim(-150000, 450000)
                ax1.set_ylim(-250000, 450000)
                ax1.set_aspect('equal')
                ax1.axis('off')
                earth = plt.Circle((0, 0), R_E * 3, color='dodgerblue', zorder=5)
                ax1.add_patch(earth)

                moon_plot, = ax1.plot([], [], 'o', color='lightgray', markersize=10)
                sc_plot, = ax1.plot([], [], 'o', color='orange', markersize=5, zorder=6)
                sc_trail, = ax1.plot([], [], '-', color='orange', alpha=0.4, linewidth=1)
                info_text = ax1.text(-140000, 400000, '', color='white', fontfamily='monospace')

                # middle plot: input
                ax2.set_xlim(0, 10) # 10 Days
                ax2.set_ylim(0, 1) # km^2/s
                ax2.set_xlabel("Days elapsed", color='gray')
                ax2.set_ylabel("Acceleration input (km^2/s)", color='gray')
                ax2.grid(alpha=0.2)
                accel_line, = ax2.plot([], [], color='cyan', linewidth=1.5)

                # bottom plot: total fuel
                ax3.set_xlim(0, 10) # 10 Days
                ax3.set_ylim(0, 1.1 * TOTAL_FUEL)
                ax3.set_xlabel("Days elapsed", color='gray')
                ax3.set_ylabel("Fuel used", color='gray')
                ax3.grid(alpha=0.2)
                fuel_line, = ax3.plot([], [], color='magenta', linewidth=1.5)
                total_fuel_line, = ax3.plot([], [], color='red', linewidth=5)

                plt.tight_layout()
                plt.ion()
                plt.show()

                trail_x, trail_y = [], []
                time_history, accel_ctrl_history, fuel_used_history = [], [], []

            # simulation and control loop
            while t < 10 * 24 * 3600:
                xe, ye = 0.0, 0.0 # geocentric reference frame
                xm, ym = D_EM * np.cos(OMEGA_M * t), D_EM * np.sin(OMEGA_M * t)
                d_e = np.sqrt((x - xe)**2 + (y - ye)**2) # distance from Earth
                d_m = np.sqrt((x - xm)**2 + (y - ym)**2) # distance from Moon

                # compute control action
                ax_ctrl, ay_ctrl = compute_control_action(x, y, vx, vy, xe, ye, xm, ym, fuel_used, TOTAL_FUEL, ACCEL_FUEL_CONST, moon_reached, physics_constants)
                
                if fuel_used >= TOTAL_FUEL:
                    ax_ctrl, ay_ctrl = 0.0, 0.0

                # compute gravitational acceleration
                ax_grav = -G * M_E * x / d_e**3 - G * M_M * (x - xm) / d_m**3
                ay_grav = -G * M_E * y / d_e**3 - G * M_M * (y - ym) / d_m**3
                
                # integrate dynamics
                vx += (ax_grav + ax_ctrl) * dt
                vy += (ay_grav + ay_ctrl) * dt
                x += vx * dt
                y += vy * dt
                t += dt
                
                # plots and logs updates
                days = t / (24 * 3600)
                a_ctrl = np.sqrt(ax_ctrl**2 + ax_ctrl**2)
                fuel_used += ACCEL_FUEL_CONST * a_ctrl * dt # assuming constant mass
                
                if VIEW_PLOT:
                    trail_x.append(x)
                    trail_y.append(y)
                    time_history.append(days)
                    accel_ctrl_history.append(a_ctrl)
                    fuel_used_history.append(fuel_used)
                
                    if int(t/dt) % 100 == 0:
                        moon_plot.set_data([xm], [ym])
                        sc_plot.set_data([x], [y])
                        sc_trail.set_data(trail_x, trail_y)
                        
                        accel_line.set_data(time_history, accel_ctrl_history)
                        fuel_line.set_data(time_history, fuel_used_history)
                        total_fuel_line.set_data(time_history, np.ones_like(time_history) * TOTAL_FUEL)

                        info_text.set_text(f'TIME:  {days:.2f} Days\nACCEL: {a_ctrl:.6f} km^2/s')

                        ax2.relim()
                        ax2.autoscale(enable=True, axis='y', tight=True)
                        ax3.relim()
                        ax3.autoscale(enable=True, axis='y', tight=True)
                        
                        plt.pause(1e-3)

                if d_m - R_M < 6500 and not moon_reached: # closer than Artemis II
                    print(f"\nMoon reached\n")
                    moon_reached = True
                if d_e < R_E + 100: # Kármán line
                    print(f"\nEarth reached\n")
                    break

            if VIEW_PLOT:
                plt.ioff()
                plt.pause(1.0)
                plt.close()