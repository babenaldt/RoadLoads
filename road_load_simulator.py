"""
Road Load Simulator
====================
Simulates vehicle road loads for drive cycles with variable grade.
Calculates power requirements, energy consumption, and generates plots.

Author: Generated with GitHub Copilot
Date: December 2024
"""

from __future__ import annotations

import argparse
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from dataclasses import dataclass
from datetime import datetime
from typing import Tuple, List, Optional


# =============================================================================
# Constants
# =============================================================================
AIR_DENSITY = 1.225  # kg/m³ (at sea level, 15°C); default for VehicleParams.air_density
GRAVITY = 9.81  # m/s²

# Unit conversion factors
MPS_TO_MPH = 2.23694
W_TO_HP = 0.00134102
KWH_TO_HP_HR = 1.34102
M_TO_FT = 3.28084
KG_TO_LB = 2.20462
M2_TO_FT2 = 10.7639

# Energy constants
GASOLINE_ENERGY_KWH_PER_GALLON = 33.7  # kWh per gallon of gasoline


# =============================================================================
# Data Classes
# =============================================================================
@dataclass
class VehicleParams:
    """Vehicle parameters for road load calculations."""
    mass: float  # kg
    frontal_area: float  # m²
    drag_coefficient: float  # dimensionless
    rolling_resistance: float  # dimensionless (typical: 0.01-0.02)
    
    # Vehicle class: 'bev', 'erev', or 'gasoline'
    vehicle_class: str = 'bev'
    
    # BEV/EREV parameters
    regen_efficiency: float = 0.7  # regenerative braking efficiency (0-1)
    drivetrain_efficiency: float = 0.9  # motor/inverter/drivetrain efficiency during acceleration (0-1)
    auxiliary_power: float = 0.0  # constant auxiliary power draw in Watts (HVAC, electronics, etc.)
    battery_capacity: float = 75.0  # battery capacity in kWh
    usable_battery_pct: float = 90.0  # usable percentage of battery capacity
    
    # EREV-specific parameters
    generator_power_kw: float = 0.0  # generator max output power in kW
    fuel_tank_gallons: float = 0.0  # fuel tank capacity in gallons
    bsfc_g_kwh: float = 250.0  # brake specific fuel consumption in g/kWh
    erev_mode: str = 'charge_depleting'  # 'charge_depleting', 'blended', or 'hold'
    soc_sustain_pct: float = 20.0  # SOC threshold for sustaining mode (%)
    soc_blended_threshold_pct: float = 30.0  # SOC threshold for blended mode assist (%)
    
    # Gasoline-specific parameters
    fuel_economy_mpg: float = 25.0  # fuel economy in miles per gallon
    
    # Environment
    air_density: float = AIR_DENSITY  # kg/m³ (see air_density_at_altitude)

    def __str__(self) -> str:
        base = (
            f"Vehicle Parameters:\n"
            f"  Vehicle Class: {self.vehicle_class.upper()}\n"
            f"  Mass: {self.mass:.1f} kg ({self.mass * KG_TO_LB:.1f} lb)\n"
            f"  Frontal Area: {self.frontal_area:.2f} m² ({self.frontal_area * M2_TO_FT2:.2f} ft²)\n"
            f"  Drag Coefficient: {self.drag_coefficient:.3f}\n"
            f"  Rolling Resistance: {self.rolling_resistance:.4f}\n"
            f"  Air Density: {self.air_density:.3f} kg/m³\n"
        )
        
        if self.vehicle_class == 'bev':
            base += (
                f"  Drivetrain Efficiency: {self.drivetrain_efficiency * 100:.1f}%\n"
                f"  Regen Efficiency: {self.regen_efficiency * 100:.1f}%\n"
                f"  Auxiliary Power: {self.auxiliary_power:.0f} W\n"
                f"  Battery Capacity: {self.battery_capacity:.1f} kWh\n"
                f"  Usable Battery: {self.usable_battery_pct:.0f}%"
            )
        elif self.vehicle_class == 'erev':
            base += (
                f"  Drivetrain Efficiency: {self.drivetrain_efficiency * 100:.1f}%\n"
                f"  Regen Efficiency: {self.regen_efficiency * 100:.1f}%\n"
                f"  Auxiliary Power: {self.auxiliary_power:.0f} W\n"
                f"  Battery Capacity: {self.battery_capacity:.1f} kWh\n"
                f"  Usable Battery: {self.usable_battery_pct:.0f}%\n"
                f"  Generator Power: {self.generator_power_kw:.1f} kW\n"
                f"  Fuel Tank: {self.fuel_tank_gallons:.1f} gal\n"
                f"  BSFC: {self.bsfc_g_kwh:.0f} g/kWh\n"
                f"  EREV Mode: {self.erev_mode}\n"
                f"  SOC Sustain Threshold: {self.soc_sustain_pct:.0f}%"
            )
        elif self.vehicle_class == 'gasoline':
            base += (
                f"  Fuel Tank: {self.fuel_tank_gallons:.1f} gal\n"
                f"  Fuel Economy: {self.fuel_economy_mpg:.1f} MPG"
            )
        
        return base


@dataclass
class DriveCyclePoint:
    """Single point in a drive cycle."""
    time: float  # seconds
    speed: float  # m/s
    grade: float  # percent (e.g., 6.0 for 6%)


@dataclass
class SimulationResults:
    """Results from road load simulation."""
    time: np.ndarray  # seconds
    speed: np.ndarray  # m/s
    grade: np.ndarray  # percent
    acceleration: np.ndarray  # m/s²
    power: np.ndarray  # Watts (positive = traction, negative = regen)
    energy_cumulative: np.ndarray  # Joules
    
    # Force components (for analysis)
    force_aero: np.ndarray  # N
    force_rolling: np.ndarray  # N
    force_grade: np.ndarray  # N
    force_accel: np.ndarray  # N
    force_total: np.ndarray  # N

    @property
    def peak_power_traction(self) -> float:
        """Peak traction power in Watts."""
        return float(np.max(self.power))

    @property
    def peak_power_regen(self) -> float:
        """Peak regenerative power in Watts (returned as positive value)."""
        return float(-np.min(self.power))

    @property
    def average_power(self) -> float:
        """Average power in Watts."""
        return float(np.mean(self.power))

    @property
    def total_energy(self) -> float:
        """Total net energy in Joules."""
        return float(self.energy_cumulative[-1])

    @property
    def traction_energy(self) -> float:
        """Total traction energy (positive power only) in Joules."""
        dt = np.diff(self.time, prepend=0)
        positive_power = np.maximum(self.power, 0)
        return float(np.sum(positive_power * dt))

    @property
    def regen_energy(self) -> float:
        """Total regenerated energy (negative power) in Joules."""
        dt = np.diff(self.time, prepend=0)
        negative_power = np.minimum(self.power, 0)
        return float(-np.sum(negative_power * dt))


# =============================================================================
# Drive Cycle Loading
# =============================================================================
def load_drive_cycle(filepath: str, speed_unit: str = 'mps') -> List[DriveCyclePoint]:
    """
    Load drive cycle from CSV file.
    
    Expected CSV format:
        time,speed,grade
        0,0,0
        1,5.2,0
        ...
    
    Note: Speed values in CSV are read as m/s (meters per second) unless
          speed_unit says otherwise. The bundled drive cycles are in m/s.
    
    Args:
        filepath: Path to CSV file
        speed_unit: 'mps' for m/s, 'mph' for miles per hour
        
    Returns:
        List of DriveCyclePoint objects
    """
    if speed_unit not in ('mps', 'mph'):
        raise ValueError(f"speed_unit must be 'mps' or 'mph', not {speed_unit!r}")
    to_mps = 1.0 if speed_unit == 'mps' else 1.0 / MPS_TO_MPH
    cycle_points = []
    
    with open(filepath, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            time = float(row['time'])
            speed = float(row['speed']) * to_mps
            grade = float(row.get('grade', 0))  # Default grade to 0 if not provided
            
            cycle_points.append(DriveCyclePoint(time=time, speed=speed, grade=grade))
    
    return cycle_points


# =============================================================================
# Physics Calculations
# =============================================================================
def air_density_at_altitude(altitude_m: float, temperature_c: Optional[float] = None) -> float:
    """
    Air density in kg/m³ from the International Standard Atmosphere.
    
    Args:
        altitude_m: Altitude above sea level in meters (up to 11,000)
        temperature_c: Actual air temperature. Defaults to the standard
            temperature for the altitude (15°C at sea level, -6.5°C per km).
    """
    if not -500 <= altitude_m <= 11000:
        raise ValueError("Altitude must be between -500 and 11,000 meters")
    standard_temp_k = 288.15 - 0.0065 * altitude_m
    pressure_pa = 101325.0 * (standard_temp_k / 288.15) ** 5.25588
    temp_k = standard_temp_k if temperature_c is None else temperature_c + 273.15
    return pressure_pa / (287.05 * temp_k)


def add_air_density_arguments(parser: argparse.ArgumentParser) -> None:
    """Add --air-density and --altitude-ft (one or the other) to a study's command line."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--air-density', type=float, default=AIR_DENSITY, metavar='KG_M3',
                       help=f'Air density in kg/m³ (default: {AIR_DENSITY}, sea level)')
    group.add_argument('--altitude-ft', type=float, metavar='FEET',
                       help='Use standard air density for this altitude instead')


def air_density_from_arguments(args: argparse.Namespace) -> float:
    """Air density in kg/m³ chosen by the arguments from add_air_density_arguments."""
    if args.altitude_ft is not None:
        return air_density_at_altitude(args.altitude_ft / M_TO_FT)
    if args.air_density <= 0:
        raise ValueError("Air density must be greater than zero")
    return args.air_density


def electrical_power(vehicle: VehicleParams, power):
    """
    Convert power from calculate_road_load to power drawn from the battery or generator.
    
    Traction pays drivetrain losses. Negative power is regen, which already has
    regen efficiency applied.
    """
    return np.where(np.asarray(power) > 0, power / vehicle.drivetrain_efficiency, power)


def steady_state_power(vehicle: VehicleParams, speed_mps: float) -> float:
    """Electrical power in Watts to hold a speed on flat ground, including auxiliaries."""
    p_aero = 0.5 * vehicle.air_density * vehicle.drag_coefficient * vehicle.frontal_area * speed_mps**3
    p_rolling = vehicle.rolling_resistance * vehicle.mass * GRAVITY * speed_mps
    return (p_aero + p_rolling + vehicle.auxiliary_power) / vehicle.drivetrain_efficiency


def calculate_road_load(
    vehicle: VehicleParams,
    cycle: List[DriveCyclePoint]
) -> SimulationResults:
    """
    Calculate road load forces and power for a drive cycle.
    
    Road load equation:
        F_total = F_aero + F_rolling + F_grade + F_accel
        
    Where:
        F_aero = 0.5 * ρ * Cd * A * v²
        F_rolling = Crr * m * g * cos(θ)
        F_grade = m * g * sin(θ)
        F_accel = m * a
        
    Args:
        vehicle: Vehicle parameters
        cycle: Drive cycle data
        
    Returns:
        SimulationResults object with all calculated values
    """
    n = len(cycle)
    
    # Extract arrays
    time = np.array([p.time for p in cycle])
    speed = np.array([p.speed for p in cycle])
    grade_percent = np.array([p.grade for p in cycle])
    
    # Convert grade from percent to radians
    grade_rad = np.arctan(grade_percent / 100)
    
    # Calculate acceleration (forward difference, zero at start)
    acceleration = np.zeros(n)
    dt = np.diff(time)
    dv = np.diff(speed)
    # Avoid division by zero
    valid_dt = dt > 0
    acceleration[1:][valid_dt] = dv[valid_dt] / dt[valid_dt]
    
    # Calculate forces
    # Aerodynamic drag: F = 0.5 * ρ * Cd * A * v²
    force_aero = 0.5 * vehicle.air_density * vehicle.drag_coefficient * vehicle.frontal_area * speed**2
    
    # Rolling resistance: F = Crr * m * g * cos(θ)
    force_rolling = vehicle.rolling_resistance * vehicle.mass * GRAVITY * np.cos(grade_rad)
    
    # Grade force: F = m * g * sin(θ)
    force_grade = vehicle.mass * GRAVITY * np.sin(grade_rad)
    
    # Acceleration force: F = m * a
    force_accel = vehicle.mass * acceleration
    
    # Total force at wheels
    force_total = force_aero + force_rolling + force_grade + force_accel
    
    # Power = Force * Velocity
    power_raw = force_total * speed
    
    # Apply regenerative braking efficiency for negative power (braking)
    power = np.where(
        power_raw < 0,
        power_raw * vehicle.regen_efficiency,  # Regen: only recover portion of energy
        power_raw
    )
    
    # Add continuous auxiliary power drain (HVAC, electronics, etc.)
    power = power + vehicle.auxiliary_power
    
    # Calculate cumulative energy (trapezoidal integration)
    dt_full = np.diff(time, prepend=0)
    energy_cumulative = np.cumsum(power * dt_full)
    
    return SimulationResults(
        time=time,
        speed=speed,
        grade=grade_percent,
        acceleration=acceleration,
        power=power,
        energy_cumulative=energy_cumulative,
        force_aero=force_aero,
        force_rolling=force_rolling,
        force_grade=force_grade,
        force_accel=force_accel,
        force_total=force_total
    )


# =============================================================================
# Output Functions
# =============================================================================
def create_output_directory(base_path: str, cycle_name: str, timestamp: str) -> str:
    """Create outputs directory with run-specific subfolder."""
    run_folder = f"{cycle_name}_{timestamp}"
    full_path = os.path.join(base_path, run_folder)
    os.makedirs(full_path, exist_ok=True)
    return full_path


def generate_plots(
    results: SimulationResults,
    cycle_name: str,
    output_dir: str
) -> str:
    """
    Generate and save plots.
    
    Creates a 2x2 subplot figure with:
        - Speed vs Time
        - Power vs Time
        - Cumulative Energy vs Time
        - Grade vs Time
        
    Returns:
        Path to saved plot file
    """
    # Distance vector (miles) for x-axis
    dt = np.diff(results.time, prepend=0)
    distance_m = np.cumsum(results.speed * dt)
    distance_miles = distance_m / 1609.34

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Road Load Simulation: {cycle_name}', fontsize=14, fontweight='bold')
    
    # Speed vs Time
    ax1 = axes[0, 0]
    ax1.plot(distance_miles, results.speed * MPS_TO_MPH, 'b-', linewidth=1.5, label='mph')
    ax1.set_xlabel('Distance (miles)')
    ax1.set_ylabel('Speed (mph)', color='b')
    ax1.tick_params(axis='y', labelcolor='b')
    ax1.grid(True, alpha=0.3)
    ax1.set_title('Vehicle Speed')
    # Secondary y-axis for m/s
    ax1_twin = ax1.twinx()
    ax1_twin.plot(distance_miles, results.speed, 'b-', linewidth=1.5, alpha=0)  # Invisible, just for scale
    ax1_twin.set_ylabel('Speed (m/s)', color='gray')
    ax1_twin.tick_params(axis='y', labelcolor='gray')
    
    # Power vs Time
    ax2 = axes[0, 1]
    power_kw = results.power / 1000
    power_hp = results.power * W_TO_HP
    ax2.plot(distance_miles, power_kw, 'r-', linewidth=1.5)
    ax2.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax2.fill_between(distance_miles, 0, power_kw, where=power_kw >= 0, 
                     color='red', alpha=0.3, label='Traction')
    ax2.fill_between(distance_miles, 0, power_kw, where=power_kw < 0,
                     color='green', alpha=0.3, label='Regen')
    ax2.set_xlabel('Distance (miles)')
    ax2.set_ylabel('Power (kW)', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc='upper right')
    ax2.set_title('Power Demand')
    # Secondary y-axis for hp
    ax2_twin = ax2.twinx()
    ax2_twin.set_ylabel('Power (hp)', color='gray')
    ax2_twin.set_ylim(ax2.get_ylim()[0] * W_TO_HP * 1000, ax2.get_ylim()[1] * W_TO_HP * 1000)
    ax2_twin.tick_params(axis='y', labelcolor='gray')
    
    # Cumulative Energy vs Time
    ax3 = axes[1, 0]
    energy_kwh = results.energy_cumulative / 3.6e6  # J to kWh
    ax3.plot(distance_miles, energy_kwh, 'g-', linewidth=1.5)
    ax3.set_xlabel('Distance (miles)')
    ax3.set_ylabel('Cumulative Energy (kWh)', color='g')
    ax3.tick_params(axis='y', labelcolor='g')
    ax3.grid(True, alpha=0.3)
    ax3.set_title('Energy Consumption')
    # Mark final value
    ax3.annotate(f'{energy_kwh[-1]:.3f} kWh', 
                 xy=(distance_miles[-1], energy_kwh[-1]),
                 xytext=(-50, 10), textcoords='offset points',
                 fontsize=10, color='g',
                 arrowprops=dict(arrowstyle='->', color='g', alpha=0.5))
    
    # Grade vs Time
    ax4 = axes[1, 1]
    ax4.plot(distance_miles, results.grade, 'm-', linewidth=1.5)
    ax4.axhline(y=0, color='k', linestyle='-', linewidth=0.5)
    ax4.fill_between(distance_miles, 0, results.grade, alpha=0.3, color='m')
    ax4.set_xlabel('Distance (miles)')
    ax4.set_ylabel('Grade (%)')
    ax4.grid(True, alpha=0.3)
    ax4.set_title('Road Grade')
    
    plt.tight_layout()
    
    # Save plot
    plot_filename = "plots.png"
    plot_path = os.path.join(output_dir, plot_filename)
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    return plot_path


def generate_erev_plots(
    base_results: SimulationResults,
    erev_results: EREVResults,
    cycle_name: str,
    output_dir: str
) -> str:
    """Generate EREV-specific plots (distance-based).

    Subplots:
      - Speed vs distance
      - SOC vs distance
      - Generator output vs distance (with on/off fill)
      - Fuel remaining vs distance
    """
    dt = np.diff(base_results.time, prepend=0)
    distance_miles = np.cumsum(base_results.speed * dt) / 1609.34

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'EREV Simulation: {cycle_name}', fontsize=14, fontweight='bold')

    # SOC
    axes[0, 0].plot(erev_results.distance_miles_trace, erev_results.soc_timeline, color='g', linewidth=1.4)
    axes[0, 0].axhline(erev_results.min_soc, color='r', linestyle='--', linewidth=0.8, label='Min SOC')
    axes[0, 0].set_xlabel('Distance (miles)')
    axes[0, 0].set_ylabel('SOC (%)')
    axes[0, 0].set_title('State of Charge')
    axes[0, 0].legend(loc='best')
    axes[0, 0].grid(True, alpha=0.3)

    # Generator output
    axes[0, 1].plot(erev_results.distance_miles_trace, erev_results.generator_output_kw, color='orange', linewidth=1.4, label='Generator kW')
    axes[0, 1].fill_between(
        erev_results.distance_miles_trace,
        0,
        erev_results.generator_output_kw,
        where=erev_results.generator_on_flags > 0,
        color='orange', alpha=0.25, label='Generator On'
    )
    axes[0, 1].set_xlabel('Distance (miles)')
    axes[0, 1].set_ylabel('Power (kW)')
    axes[0, 1].set_title('Generator Output')
    axes[0, 1].legend(loc='best')
    axes[0, 1].grid(True, alpha=0.3)

    # Fuel remaining
    axes[1, 0].plot(erev_results.distance_miles_trace, erev_results.fuel_remaining_gal, color='purple', linewidth=1.4)
    axes[1, 0].set_xlabel('Distance (miles)')
    axes[1, 0].set_ylabel('Fuel Remaining (gal)')
    axes[1, 0].set_title('Fuel Remaining')
    axes[1, 0].grid(True, alpha=0.3)

    # Distance Progression (to match range report style)
    axes[1, 1].plot(erev_results.distance_miles_trace, erev_results.distance_miles_trace, color='blue', linewidth=1.2)
    axes[1, 1].set_xlabel('Distance (miles)')
    axes[1, 1].set_ylabel('Distance (miles)')
    axes[1, 1].set_title('Distance Progression')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "erev_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path
    axes[1, 1].set_title('Fuel Remaining')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "erev_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def generate_erev_range_plots(
    range_data: dict,
    cycle_name: str,
    output_dir: str
) -> str:
    """Generate plots for EREV range estimation traces."""
    distance = range_data.get('distance_miles_trace', np.array([]))
    soc = range_data.get('soc_trace', np.array([]))
    gen_kw = range_data.get('generator_output_kw', np.array([]))
    gen_on = range_data.get('generator_on_flags', np.array([]))
    fuel_rem = range_data.get('fuel_remaining_gal', np.array([]))

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'EREV Range Estimation: {cycle_name}', fontsize=14, fontweight='bold')

    # SOC
    axes[0, 0].plot(distance, soc, color='g', linewidth=1.4)
    axes[0, 0].set_xlabel('Distance (miles)')
    axes[0, 0].set_ylabel('SOC (%)')
    axes[0, 0].set_title('State of Charge')
    axes[0, 0].grid(True, alpha=0.3)

    # Generator output
    axes[0, 1].plot(distance, gen_kw, color='orange', linewidth=1.2, label='Generator kW')
    axes[0, 1].fill_between(distance, 0, gen_kw, where=gen_on > 0, color='orange', alpha=0.25, label='Generator On')
    axes[0, 1].set_xlabel('Distance (miles)')
    axes[0, 1].set_ylabel('Power (kW)')
    axes[0, 1].set_title('Generator Output')
    axes[0, 1].legend(loc='best')
    axes[0, 1].grid(True, alpha=0.3)

    # Fuel remaining
    axes[1, 0].plot(distance, fuel_rem, color='purple', linewidth=1.2)
    axes[1, 0].set_xlabel('Distance (miles)')
    axes[1, 0].set_ylabel('Fuel Remaining (gal)')
    axes[1, 0].set_title('Fuel Remaining')
    axes[1, 0].grid(True, alpha=0.3)

    # Cumulative distance (simple visual)
    axes[1, 1].plot(distance, distance, color='blue', linewidth=1.2)
    axes[1, 1].set_xlabel('Distance (miles)')
    axes[1, 1].set_ylabel('Distance (miles)')
    axes[1, 1].set_title('Distance Progression')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "erev_range_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def generate_erev_range_detailed_plots(
    vehicle: VehicleParams,
    cycle_filepath: str,
    range_data: dict,
    cycle_name: str,
    output_dir: str
) -> str:
    """Generate detailed plots for EREV range estimation (Speed, Power, Energy, Grade vs Distance)."""
    # Load the drive cycle to get the full data
    cycle = load_drive_cycle(cycle_filepath)
    
    # Run the simulation to get detailed results
    results = calculate_road_load(vehicle, cycle)
    
    # Calculate distance
    dt = np.diff(results.time, prepend=0)
    distance_m = np.cumsum(results.speed * dt)
    distance_miles = distance_m / 1609.34
    
    # Get the range to know how many cycles were completed
    cycles_completed = range_data.get('cycles_completed', 1)
    
    # Replicate the data for all completed cycles
    if cycles_completed > 1:
        full_distance = []
        full_speed = []
        full_power = []
        full_energy = []
        full_grade = []
        
        cycle_distance = distance_miles[-1]
        cycle_energy = results.energy_cumulative[-1]
        
        for i in range(cycles_completed):
            offset_distance = i * cycle_distance
            offset_energy = i * cycle_energy
            full_distance.extend(distance_miles + offset_distance)
            full_speed.extend(results.speed * MPS_TO_MPH)
            full_power.extend(results.power / 1000)
            full_energy.extend((results.energy_cumulative + offset_energy) / 3.6e6)
            full_grade.extend(results.grade)
        
        distance_miles = np.array(full_distance)
        speed_mph = np.array(full_speed)
        power_kw = np.array(full_power)
        energy_kwh = np.array(full_energy)
        grade = np.array(full_grade)
    else:
        speed_mph = results.speed * MPS_TO_MPH
        power_kw = results.power / 1000
        energy_kwh = results.energy_cumulative / 3.6e6
        grade = results.grade
    
    # Create 4-panel plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'EREV Range Analysis Detail: {cycle_name}', fontsize=14, fontweight='bold')
    
    # Speed vs Distance
    axes[0, 0].plot(distance_miles, speed_mph, color='b', linewidth=1.2)
    axes[0, 0].set_xlabel('Distance (miles)')
    axes[0, 0].set_ylabel('Speed (mph)')
    axes[0, 0].set_title('Speed vs Distance')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Power vs Distance
    axes[0, 1].plot(distance_miles, power_kw, color='purple', linewidth=1.0)
    axes[0, 1].fill_between(distance_miles, 0, power_kw, where=power_kw > 0, 
                            color='red', alpha=0.3, label='Traction')
    axes[0, 1].fill_between(distance_miles, 0, power_kw, where=power_kw < 0, 
                            color='green', alpha=0.3, label='Regen')
    axes[0, 1].set_xlabel('Distance (miles)')
    axes[0, 1].set_ylabel('Power (kW)')
    axes[0, 1].set_title('Power vs Distance')
    axes[0, 1].legend(loc='best')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Cumulative Energy vs Distance
    axes[1, 0].plot(distance_miles, energy_kwh, color='orange', linewidth=1.4)
    axes[1, 0].set_xlabel('Distance (miles)')
    axes[1, 0].set_ylabel('Energy (kWh)')
    axes[1, 0].set_title('Cumulative Energy')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Grade vs Distance
    axes[1, 1].fill_between(distance_miles, 0, grade, color='brown', alpha=0.4)
    axes[1, 1].plot(distance_miles, grade, color='brown', linewidth=1.2)
    axes[1, 1].set_xlabel('Distance (miles)')
    axes[1, 1].set_ylabel('Grade (%)')
    axes[1, 1].set_title('Road Grade')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "erev_range_detailed_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def generate_bev_range_detailed_plots(
    vehicle: VehicleParams,
    cycle_filepath: str,
    range_data: dict,
    cycle_name: str,
    output_dir: str
) -> str:
    """Generate detailed plots for BEV range estimation (Speed, Power, Energy, Grade vs Distance)."""
    # Load the drive cycle to get the full data
    cycle = load_drive_cycle(cycle_filepath)
    
    # Run the simulation to get detailed results
    results = calculate_road_load(vehicle, cycle)
    
    # Calculate distance
    dt = np.diff(results.time, prepend=0)
    distance_m = np.cumsum(results.speed * dt)
    distance_miles = distance_m / 1609.34
    
    # Get the range to know how many cycles were completed
    cycles_completed = range_data.get('cycles_completed', range_data.get('total_cycles', 1))
    
    # Replicate the data for all completed cycles
    if cycles_completed > 1:
        full_distance = []
        full_speed = []
        full_power = []
        full_energy = []
        full_grade = []
        
        cycle_distance = distance_miles[-1]
        cycle_energy = results.energy_cumulative[-1]
        
        for i in range(cycles_completed):
            offset_distance = i * cycle_distance
            offset_energy = i * cycle_energy
            full_distance.extend(distance_miles + offset_distance)
            full_speed.extend(results.speed * MPS_TO_MPH)
            full_power.extend(results.power / 1000)
            full_energy.extend((results.energy_cumulative + offset_energy) / 3.6e6)
            full_grade.extend(results.grade)
        
        distance_miles = np.array(full_distance)
        speed_mph = np.array(full_speed)
        power_kw = np.array(full_power)
        energy_kwh = np.array(full_energy)
        grade = np.array(full_grade)
    else:
        speed_mph = results.speed * MPS_TO_MPH
        power_kw = results.power / 1000
        energy_kwh = results.energy_cumulative / 3.6e6
        grade = results.grade
    
    # Create 4-panel plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'BEV Range Analysis Detail: {cycle_name}', fontsize=14, fontweight='bold')
    
    # Speed vs Distance
    axes[0, 0].plot(distance_miles, speed_mph, color='b', linewidth=1.2)
    axes[0, 0].set_xlabel('Distance (miles)')
    axes[0, 0].set_ylabel('Speed (mph)')
    axes[0, 0].set_title('Speed vs Distance')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Power vs Distance
    axes[0, 1].plot(distance_miles, power_kw, color='purple', linewidth=1.0)
    axes[0, 1].fill_between(distance_miles, 0, power_kw, where=power_kw > 0, 
                            color='red', alpha=0.3, label='Traction')
    axes[0, 1].fill_between(distance_miles, 0, power_kw, where=power_kw < 0, 
                            color='green', alpha=0.3, label='Regen')
    axes[0, 1].set_xlabel('Distance (miles)')
    axes[0, 1].set_ylabel('Power (kW)')
    axes[0, 1].set_title('Power vs Distance')
    axes[0, 1].legend(loc='best')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Cumulative Energy vs Distance
    axes[1, 0].plot(distance_miles, energy_kwh, color='orange', linewidth=1.4)
    axes[1, 0].set_xlabel('Distance (miles)')
    axes[1, 0].set_ylabel('Energy (kWh)')
    axes[1, 0].set_title('Cumulative Energy')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Grade vs Distance
    axes[1, 1].fill_between(distance_miles, 0, grade, color='brown', alpha=0.4)
    axes[1, 1].plot(distance_miles, grade, color='brown', linewidth=1.2)
    axes[1, 1].set_xlabel('Distance (miles)')
    axes[1, 1].set_ylabel('Grade (%)')
    axes[1, 1].set_title('Road Grade')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "bev_range_detailed_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def save_erev_range_html(
    vehicle: VehicleParams,
    range_data: dict,
    cycle_name: str,
    output_dir: str,
    plot_filename: str = "erev_range_plots.png",
    detailed_plot_filename: str = None
) -> str:
    """Generate and save HTML report for EREV range estimation."""
    
    # Extract range data
    range_miles = range_data.get('range_miles', 0)
    range_km = range_data.get('range_km', 0)
    ev_only_miles = range_data.get('ev_only_miles', 0)
    generator_miles = range_data.get('generator_miles', 0)
    battery_energy_kwh = range_data.get('battery_energy_kwh', 0)
    ev_battery_energy_kwh = range_data.get('ev_battery_energy_kwh', 0)
    power_limited_miles = range_data.get('power_limited_miles', 0)
    fuel_used_gallons = range_data.get('fuel_used_gallons', 0)
    final_soc = range_data.get('final_soc', 0)
    cycles_completed = range_data.get('cycles_completed', 0)
    mpge = range_data.get('mpge', 0)
    kwh_per_mile = range_data.get('kwh_per_mile', 0)
    initial_ev_range_miles = range_data.get('initial_ev_range_miles', 0)
    
    # Calculate additional metrics
    ev_percentage = (ev_only_miles / range_miles * 100) if range_miles > 0 else 0
    generator_percentage = (generator_miles / range_miles * 100) if range_miles > 0 else 0
    fuel_economy_mpg = generator_miles / fuel_used_gallons if fuel_used_gallons > 0 else 0
    
    # Calculate energy breakdown
    fuel_energy_kwh = fuel_used_gallons * GASOLINE_ENERGY_KWH_PER_GALLON
    total_energy_kwh = battery_energy_kwh + fuel_energy_kwh
    battery_energy_pct = (battery_energy_kwh / total_energy_kwh * 100) if total_energy_kwh > 0 else 0
    fuel_energy_pct = (fuel_energy_kwh / total_energy_kwh * 100) if total_energy_kwh > 0 else 0
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>EREV Range Report: {cycle_name}</title>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .container {{
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            padding: 30px;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 15px;
            margin-bottom: 20px;
        }}
        h2 {{
            color: #34495e;
            margin: 25px 0 15px 0;
            padding-bottom: 10px;
            border-bottom: 1px solid #eee;
        }}
        .meta {{
            color: #7f8c8d;
            font-size: 0.9em;
            margin-bottom: 20px;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .card {{
            background: #f8f9fa;
            border-radius: 8px;
            padding: 20px;
            border-left: 4px solid #3498db;
        }}
        .card.range {{
            border-left-color: #9b59b6;
        }}
        .card.energy {{
            border-left-color: #27ae60;
        }}
        .card.fuel {{
            border-left-color: #e67e22;
        }}
        .card.efficiency {{
            border-left-color: #16a085;
        }}
        .card h3 {{
            color: #2c3e50;
            font-size: 0.9em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }}
        .value {{
            font-size: 1.8em;
            font-weight: bold;
            color: #2c3e50;
        }}
        .unit {{
            font-size: 0.5em;
            color: #7f8c8d;
            font-weight: normal;
        }}
        .secondary {{
            color: #95a5a6;
            font-size: 0.9em;
            margin-top: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: #f8f9fa;
            font-weight: 600;
            color: #2c3e50;
        }}
        tr:hover {{
            background: #f8f9fa;
        }}
        .plot-container {{
            margin: 30px 0;
            text-align: center;
        }}
        .plot-container img {{
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .footer {{
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #eee;
            color: #7f8c8d;
            font-size: 0.85em;
            text-align: center;
        }}
        .progress-bar {{
            width: 100%;
            height: 30px;
            background: #ecf0f1;
            border-radius: 15px;
            overflow: hidden;
            margin: 10px 0;
        }}
        .progress-fill {{
            height: 100%;
            float: left;
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 0.8em;
            font-weight: bold;
        }}
        .ev-portion {{
            background: linear-gradient(90deg, #27ae60, #2ecc71);
        }}
        .gen-portion {{
            background: linear-gradient(90deg, #e67e22, #f39c12);
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>⚡🔋 EREV Range Estimation Report</h1>
        <div class="meta">
            <strong>Drive Cycle:</strong> {cycle_name} &nbsp;|&nbsp;
            <strong>Date:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp;
            <strong>EREV Mode:</strong> {vehicle.erev_mode}
        </div>

        <h2>📊 Total Range</h2>
        <div class="grid">
            <div class="card range">
                <h3>Total Range</h3>
                <div class="value">{range_miles:.1f} <span class="unit">mi</span></div>
                <div class="secondary">{range_km:.1f} km</div>
            </div>
            <div class="card range">
                <h3>EV-Only Range</h3>
                <div class="value">{ev_only_miles:.1f} <span class="unit">mi</span></div>
                <div class="secondary">{ev_percentage:.1f}% of total</div>
            </div>
            <div class="card range">
                <h3>Generator-Assisted Range</h3>
                <div class="value">{generator_miles:.1f} <span class="unit">mi</span></div>
                <div class="secondary">{generator_percentage:.1f}% of total</div>
                {f'<div class="secondary">{power_limited_miles:.1f} mi below cycle speed (generator at its limit)</div>' if power_limited_miles > 0 else ''}
            </div>
            <div class="card range">
                <h3>Cycles Completed</h3>
                <div class="value">{cycles_completed}</div>
                <div class="secondary">Drive cycles</div>
            </div>
        </div>

        <h2>🔌 Range Breakdown</h2>
        <div class="progress-bar">
            <div class="progress-fill ev-portion" style="width: {ev_percentage:.1f}%">
                EV: {ev_only_miles:.0f} mi
            </div>
            <div class="progress-fill gen-portion" style="width: {generator_percentage:.1f}%">
                Generator: {generator_miles:.0f} mi
            </div>
        </div>

        <h2>⚡ Energy Consumption</h2>
        <div class="grid">
            <div class="card energy">
                <h3>Battery Energy Used</h3>
                <div class="value">{battery_energy_kwh:.2f} <span class="unit">kWh</span></div>
                <div class="secondary">{battery_energy_pct:.1f}% of total energy</div>
            </div>
            <div class="card energy">
                <h3>Fuel Energy Used</h3>
                <div class="value">{fuel_energy_kwh:.2f} <span class="unit">kWh</span></div>
                <div class="secondary">{fuel_energy_pct:.1f}% of total energy</div>
            </div>
            <div class="card energy">
                <h3>Total Energy</h3>
                <div class="value">{total_energy_kwh:.2f} <span class="unit">kWh</span></div>
                <div class="secondary">{kwh_per_mile:.3f} kWh/mi</div>
            </div>
            <div class="card energy">
                <h3>Final State of Charge</h3>
                <div class="value">{final_soc:.1f} <span class="unit">%</span></div>
                <div class="secondary">Battery SOC</div>
            </div>
        </div>

        <h2>⛽ Fuel Consumption</h2>
        <div class="grid">
            <div class="card fuel">
                <h3>Fuel Used</h3>
                <div class="value">{fuel_used_gallons:.3f} <span class="unit">gal</span></div>
                <div class="secondary">{fuel_used_gallons * 3.78541:.2f} liters</div>
            </div>
            <div class="card fuel">
                <h3>Generator Fuel Economy</h3>
                <div class="value">{fuel_economy_mpg:.1f} <span class="unit">MPG</span></div>
                <div class="secondary">During generator operation</div>
            </div>
            <div class="card fuel">
                <h3>Tank Capacity</h3>
                <div class="value">{vehicle.fuel_tank_gallons:.1f} <span class="unit">gal</span></div>
                <div class="secondary">{(fuel_used_gallons/vehicle.fuel_tank_gallons*100):.1f}% used</div>
            </div>
            <div class="card fuel">
                <h3>Fuel Remaining</h3>
                <div class="value">{vehicle.fuel_tank_gallons - fuel_used_gallons:.2f} <span class="unit">gal</span></div>
                <div class="secondary">{((1-fuel_used_gallons/vehicle.fuel_tank_gallons)*100):.1f}% remaining</div>
            </div>
        </div>

        <h2>📈 Efficiency Metrics</h2>
        <div class="grid">
            <div class="card efficiency">
                <h3>Combined MPGe</h3>
                <div class="value">{mpge:.1f} <span class="unit">MPGe</span></div>
                <div class="secondary">Miles per gallon equivalent</div>
            </div>
            <div class="card efficiency">
                <h3>Energy per Mile</h3>
                <div class="value">{kwh_per_mile:.3f} <span class="unit">kWh/mi</span></div>
                <div class="secondary">{kwh_per_mile * 1000:.1f} Wh/mi</div>
            </div>
            <div class="card efficiency">
                <h3>Battery Efficiency</h3>
                <div class="value">{(ev_battery_energy_kwh/ev_only_miles if ev_only_miles > 0 else 0):.3f} <span class="unit">kWh/mi</span></div>
                <div class="secondary">EV-only portion</div>
            </div>
            <div class="card efficiency">
                <h3>Generator Efficiency</h3>
                <div class="value">{vehicle.bsfc_g_kwh:.0f} <span class="unit">g/kWh</span></div>
                <div class="secondary">BSFC rating</div>
            </div>
        </div>

        <h2>🚙 Vehicle Configuration</h2>
        <table>
            <tr>
                <th>Parameter</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Vehicle Class</td>
                <td>EREV (Extended Range Electric Vehicle)</td>
            </tr>
            <tr>
                <td>EREV Mode</td>
                <td>{vehicle.erev_mode.replace('_', ' ').title()}</td>
            </tr>
            <tr>
                <td>Mass</td>
                <td>{vehicle.mass:.1f} kg ({vehicle.mass * KG_TO_LB:.1f} lb)</td>
            </tr>
            <tr>
                <td>Frontal Area</td>
                <td>{vehicle.frontal_area:.2f} m² ({vehicle.frontal_area * M2_TO_FT2:.2f} ft²)</td>
            </tr>
            <tr>
                <td>Drag Coefficient</td>
                <td>{vehicle.drag_coefficient:.3f}</td>
            </tr>
            <tr>
                <td>Rolling Resistance</td>
                <td>{vehicle.rolling_resistance:.4f}</td>
            </tr>
            <tr>
                <td>Air Density</td>
                <td>{vehicle.air_density:.3f} kg/m³</td>
            </tr>
            <tr>
                <td>Battery Capacity</td>
                <td>{vehicle.battery_capacity:.1f} kWh ({vehicle.usable_battery_pct:.0f}% usable)</td>
            </tr>
            <tr>
                <td>Generator Power</td>
                <td>{vehicle.generator_power_kw:.1f} kW</td>
            </tr>
            <tr>
                <td>Fuel Tank Capacity</td>
                <td>{vehicle.fuel_tank_gallons:.1f} gallons</td>
            </tr>
            <tr>
                <td>SOC Sustain Threshold</td>
                <td>{vehicle.soc_sustain_pct:.0f}%</td>
            </tr>
            <tr>
                <td>Regen Efficiency</td>
                <td>{vehicle.regen_efficiency * 100:.1f}%</td>
            </tr>
            <tr>
                <td>Auxiliary Power</td>
                <td>{vehicle.auxiliary_power:.0f} W</td>
            </tr>
        </table>

        <h2>📈 Range Estimation Plots</h2>
        <div class="plot-container">
            <img src="{plot_filename}" alt="EREV Range Plots">
        </div>
        
        {f'<h2>📊 Detailed Drive Cycle Analysis</h2><div class="plot-container"><img src="{detailed_plot_filename}" alt="EREV Detailed Plots"></div>' if detailed_plot_filename else ''}

        <div class="footer">
            Generated by Road Load Simulator - EREV Range Analysis | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>
"""
    
    filename = "erev_range_report.html"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return filepath


def generate_bev_range_plots(
    range_data: dict,
    cycle_name: str,
    output_dir: str
) -> str:
    """Generate a simple BEV range summary plot (bars for range and energy)."""
    range_mi = range_data.get('range_miles', 0)
    energy_per_mile = range_data.get('energy_per_mile', 0)
    energy_used = range_data.get('energy_used_kwh', 0)
    cycles_completed = range_data.get('cycles_completed', range_data.get('total_cycles', 0))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f'BEV Range Summary: {cycle_name}', fontsize=14, fontweight='bold')

    axes[0].bar(['Range'], [range_mi], color='#2c7be5')
    axes[0].set_ylabel('Miles')
    axes[0].set_title('Estimated Range')
    axes[0].grid(True, axis='y', alpha=0.3)

    axes[1].bar(['Energy/mi', 'Energy Used'], [energy_per_mile, energy_used], color=['#52b788', '#f6aa1c'])
    axes[1].set_ylabel('kWh')
    axes[1].set_title('Energy Metrics')
    axes[1].grid(True, axis='y', alpha=0.3)

    for ax in axes:
        for label in ax.get_xticklabels():
            label.set_rotation(0)

    fig.text(0.02, 0.02, f"Cycles completed: {cycles_completed}", fontsize=9)
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "bev_range_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def save_bev_range_html(
    vehicle: VehicleParams,
    range_data: dict,
    cycle_name: str,
    output_dir: str,
    plot_filename: str = "bev_range_plots.png",
    detailed_plot_filename: str = None
) -> str:
    """Generate and save HTML report for BEV range estimation."""
    
    # Extract range data
    range_miles = range_data.get('range_miles', 0)
    range_km = range_data.get('range_km', 0)
    energy_per_mile = range_data.get('energy_per_mile', 0)
    energy_per_km = range_data.get('energy_per_km', 0)
    energy_used_kwh = range_data.get('energy_used_kwh', 0)
    cycles_completed = range_data.get('cycles_completed', range_data.get('total_cycles', 0))
    final_soc = range_data.get('final_soc', 0)
    
    # Calculate additional metrics
    usable_capacity_kwh = vehicle.battery_capacity * (vehicle.usable_battery_pct / 100.0)
    battery_used_pct = (energy_used_kwh / usable_capacity_kwh * 100) if usable_capacity_kwh > 0 else 0
    wh_per_mile = energy_per_mile * 1000
    mpge = range_miles / (energy_used_kwh / 33.7) if energy_used_kwh > 0 else 0
    
    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>BEV Range Report: {cycle_name}</title>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .container {{
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            padding: 30px;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 15px;
            margin-bottom: 20px;
        }}
        h2 {{
            color: #34495e;
            margin: 25px 0 15px 0;
            padding-bottom: 10px;
            border-bottom: 1px solid #eee;
        }}
        .meta {{
            color: #7f8c8d;
            font-size: 0.9em;
            margin-bottom: 20px;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .card {{
            background: #f8f9fa;
            border-radius: 8px;
            padding: 20px;
            border-left: 4px solid #3498db;
        }}
        .card.range {{
            border-left-color: #2c7be5;
        }}
        .card.energy {{
            border-left-color: #27ae60;
        }}
        .card.efficiency {{
            border-left-color: #16a085;
        }}
        .card.battery {{
            border-left-color: #9b59b6;
        }}
        .card h3 {{
            color: #2c3e50;
            font-size: 0.9em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }}
        .value {{
            font-size: 1.8em;
            font-weight: bold;
            color: #2c3e50;
        }}
        .unit {{
            font-size: 0.5em;
            color: #7f8c8d;
            font-weight: normal;
        }}
        .secondary {{
            color: #95a5a6;
            font-size: 0.9em;
            margin-top: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: #f8f9fa;
            font-weight: 600;
            color: #2c3e50;
        }}
        tr:hover {{
            background: #f8f9fa;
        }}
        .plot-container {{
            margin: 30px 0;
            text-align: center;
        }}
        .plot-container img {{
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .footer {{
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #eee;
            color: #7f8c8d;
            font-size: 0.85em;
            text-align: center;
        }}
        .progress-bar {{
            width: 100%;
            height: 30px;
            background: #ecf0f1;
            border-radius: 15px;
            overflow: hidden;
            margin: 10px 0;
        }}
        .progress-fill {{
            height: 100%;
            background: linear-gradient(90deg, #2c7be5, #3498db);
            display: flex;
            align-items: center;
            justify-content: center;
            color: white;
            font-size: 0.8em;
            font-weight: bold;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔋 BEV Range Estimation Report</h1>
        <div class="meta">
            <strong>Drive Cycle:</strong> {cycle_name} &nbsp;|&nbsp;
            <strong>Date:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp;
            <strong>Vehicle Type:</strong> Battery Electric Vehicle
        </div>

        <h2>📊 Range Summary</h2>
        <div class="grid">
            <div class="card range">
                <h3>Estimated Range</h3>
                <div class="value">{range_miles:.1f} <span class="unit">mi</span></div>
                <div class="secondary">{range_km:.1f} km</div>
            </div>
            <div class="card range">
                <h3>Cycles Completed</h3>
                <div class="value">{cycles_completed}</div>
                <div class="secondary">Drive cycles</div>
            </div>
            <div class="card battery">
                <h3>Battery Capacity Used</h3>
                <div class="value">{battery_used_pct:.1f} <span class="unit">%</span></div>
                <div class="secondary">{energy_used_kwh:.2f} kWh of {usable_capacity_kwh:.1f} kWh</div>
            </div>
            <div class="card battery">
                <h3>Final SOC</h3>
                <div class="value">{final_soc:.1f} <span class="unit">%</span></div>
                <div class="secondary">State of charge</div>
            </div>
        </div>

        <h2>🔌 Battery Usage</h2>
        <div class="progress-bar">
            <div class="progress-fill" style="width: {battery_used_pct:.1f}%">
                {energy_used_kwh:.2f} kWh used ({battery_used_pct:.1f}%)
            </div>
        </div>

        <h2>⚡ Energy Consumption</h2>
        <div class="grid">
            <div class="card energy">
                <h3>Energy Used</h3>
                <div class="value">{energy_used_kwh:.2f} <span class="unit">kWh</span></div>
                <div class="secondary">{energy_used_kwh * 3.6:.1f} MJ</div>
            </div>
            <div class="card energy">
                <h3>Energy per Mile</h3>
                <div class="value">{energy_per_mile:.3f} <span class="unit">kWh/mi</span></div>
                <div class="secondary">{wh_per_mile:.1f} Wh/mi</div>
            </div>
            <div class="card energy">
                <h3>Energy per Kilometer</h3>
                <div class="value">{energy_per_km:.3f} <span class="unit">kWh/km</span></div>
                <div class="secondary">{energy_per_km * 1000:.1f} Wh/km</div>
            </div>
            <div class="card energy">
                <h3>Battery Capacity</h3>
                <div class="value">{vehicle.battery_capacity:.1f} <span class="unit">kWh</span></div>
                <div class="secondary">{vehicle.usable_battery_pct:.0f}% usable ({usable_capacity_kwh:.1f} kWh)</div>
            </div>
        </div>

        <h2>📈 Efficiency Metrics</h2>
        <div class="grid">
            <div class="card efficiency">
                <h3>MPGe</h3>
                <div class="value">{mpge:.1f} <span class="unit">MPGe</span></div>
                <div class="secondary">Miles per gallon equivalent</div>
            </div>
            <div class="card efficiency">
                <h3>Wh per Mile</h3>
                <div class="value">{wh_per_mile:.0f} <span class="unit">Wh/mi</span></div>
                <div class="secondary">Energy efficiency</div>
            </div>
            <div class="card efficiency">
                <h3>Miles per kWh</h3>
                <div class="value">{(1/energy_per_mile if energy_per_mile > 0 else 0):.2f} <span class="unit">mi/kWh</span></div>
                <div class="secondary">Distance efficiency</div>
            </div>
            <div class="card efficiency">
                <h3>Regen Efficiency</h3>
                <div class="value">{vehicle.regen_efficiency * 100:.0f} <span class="unit">%</span></div>
                <div class="secondary">Regenerative braking</div>
            </div>
        </div>

        <h2>🚙 Vehicle Configuration</h2>
        <table>
            <tr>
                <th>Parameter</th>
                <th>Value</th>
            </tr>
            <tr>
                <td>Vehicle Class</td>
                <td>BEV (Battery Electric Vehicle)</td>
            </tr>
            <tr>
                <td>Mass</td>
                <td>{vehicle.mass:.1f} kg ({vehicle.mass * KG_TO_LB:.1f} lb)</td>
            </tr>
            <tr>
                <td>Frontal Area</td>
                <td>{vehicle.frontal_area:.2f} m² ({vehicle.frontal_area * M2_TO_FT2:.2f} ft²)</td>
            </tr>
            <tr>
                <td>Drag Coefficient</td>
                <td>{vehicle.drag_coefficient:.3f}</td>
            </tr>
            <tr>
                <td>Rolling Resistance</td>
                <td>{vehicle.rolling_resistance:.4f}</td>
            </tr>
            <tr>
                <td>Air Density</td>
                <td>{vehicle.air_density:.3f} kg/m³</td>
            </tr>
            <tr>
                <td>Battery Capacity (Total)</td>
                <td>{vehicle.battery_capacity:.1f} kWh</td>
            </tr>
            <tr>
                <td>Usable Battery Capacity</td>
                <td>{usable_capacity_kwh:.1f} kWh ({vehicle.usable_battery_pct:.0f}%)</td>
            </tr>
            <tr>
                <td>Regen Efficiency</td>
                <td>{vehicle.regen_efficiency * 100:.1f}%</td>
            </tr>
            <tr>
                <td>Auxiliary Power</td>
                <td>{vehicle.auxiliary_power:.0f} W</td>
            </tr>
        </table>

        <h2>📈 Range Estimation Plots</h2>
        <div class="plot-container">
            <img src="{plot_filename}" alt="BEV Range Plots">
        </div>
        
        {f'<h2>📊 Detailed Drive Cycle Analysis</h2><div class="plot-container"><img src="{detailed_plot_filename}" alt="BEV Detailed Plots"></div>' if detailed_plot_filename else ''}

        <div class="footer">
            Generated by Road Load Simulator - BEV Range Analysis | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>
"""
    
    filename = "bev_range_report.html"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return filepath


def generate_bev_plots(
    results: SimulationResults,
    cycle_name: str,
    output_dir: str
) -> str:
    """Generate BEV-focused plots including efficiency vs distance."""
    dt = np.diff(results.time, prepend=0)
    distance_m = np.cumsum(results.speed * dt)
    distance_miles = distance_m / 1609.34
    power_kw = results.power / 1000
    energy_kwh = results.energy_cumulative / 3.6e6

    # Cumulative efficiency (Wh/mi)
    with np.errstate(divide='ignore', invalid='ignore'):
        wh_per_mile = np.where(distance_miles > 0, energy_kwh * 1000 / distance_miles, 0)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'BEV Simulation: {cycle_name}', fontsize=14, fontweight='bold')

    # Speed
    axes[0, 0].plot(distance_miles, results.speed * MPS_TO_MPH, color='b', linewidth=1.4)
    axes[0, 0].set_xlabel('Distance (miles)')
    axes[0, 0].set_ylabel('Speed (mph)')
    axes[0, 0].set_title('Vehicle Speed')
    axes[0, 0].grid(True, alpha=0.3)

    # Power
    axes[0, 1].plot(distance_miles, power_kw, color='r', linewidth=1.4)
    axes[0, 1].axhline(0, color='k', linewidth=0.5)
    axes[0, 1].set_xlabel('Distance (miles)')
    axes[0, 1].set_ylabel('Power (kW)')
    axes[0, 1].set_title('Power Demand')
    axes[0, 1].grid(True, alpha=0.3)

    # Cumulative Energy
    axes[1, 0].plot(distance_miles, energy_kwh, color='g', linewidth=1.4)
    axes[1, 0].set_xlabel('Distance (miles)')
    axes[1, 0].set_ylabel('Energy (kWh)')
    axes[1, 0].set_title('Cumulative Energy')
    axes[1, 0].grid(True, alpha=0.3)

    # Efficiency
    axes[1, 1].plot(distance_miles, wh_per_mile, color='purple', linewidth=1.4)
    axes[1, 1].set_xlabel('Distance (miles)')
    axes[1, 1].set_ylabel('Wh/mi')
    axes[1, 1].set_title('Cumulative Efficiency')
    axes[1, 1].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "bev_plots.png")
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.close()
    return plot_path


def save_erev_timeseries_csv(
    erev_trace: dict,
    output_dir: str,
    filename: str = "erev_timeseries.csv"
) -> str:
    """Save EREV time-series data (SOC, generator, fuel) to CSV.

    Expects keys: time_trace, distance_miles_trace, soc_trace, generator_output_kw, generator_on_flags, fuel_remaining_gal.
    """
    filepath = os.path.join(output_dir, filename)
    time_arr = erev_trace.get('time_trace', np.array([]))
    distance = erev_trace.get('distance_miles_trace', np.array([]))
    soc = erev_trace.get('soc_trace', np.array([]))
    gen_kw = erev_trace.get('generator_output_kw', np.array([]))
    gen_on = erev_trace.get('generator_on_flags', np.array([]))
    fuel = erev_trace.get('fuel_remaining_gal', np.array([]))

    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'time_s', 'distance_miles', 'soc_pct', 'generator_kw', 'generator_on_flag', 'fuel_remaining_gal'
        ])
        for i in range(len(time_arr)):
            writer.writerow([
                f"{time_arr[i]:.2f}",
                f"{distance[i]:.5f}",
                f"{soc[i]:.3f}",
                f"{gen_kw[i]:.3f}",
                int(gen_on[i]),
                f"{fuel[i]:.4f}"
            ])
    return filepath


def save_timeseries_csv(
    results: SimulationResults,
    output_dir: str
) -> str:
    """Save full time-series data to CSV."""
    filename = "timeseries.csv"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'time_s', 'speed_mps', 'speed_mph', 'grade_percent',
            'acceleration_mps2', 'power_W', 'power_kW', 'power_hp',
            'energy_cumulative_J', 'energy_cumulative_kWh',
            'force_aero_N', 'force_rolling_N', 'force_grade_N',
            'force_accel_N', 'force_total_N'
        ])
        
        for i in range(len(results.time)):
            writer.writerow([
                f"{results.time[i]:.2f}",
                f"{results.speed[i]:.4f}",
                f"{results.speed[i] * MPS_TO_MPH:.4f}",
                f"{results.grade[i]:.2f}",
                f"{results.acceleration[i]:.4f}",
                f"{results.power[i]:.2f}",
                f"{results.power[i] / 1000:.4f}",
                f"{results.power[i] * W_TO_HP:.4f}",
                f"{results.energy_cumulative[i]:.2f}",
                f"{results.energy_cumulative[i] / 3.6e6:.6f}",
                f"{results.force_aero[i]:.2f}",
                f"{results.force_rolling[i]:.2f}",
                f"{results.force_grade[i]:.2f}",
                f"{results.force_accel[i]:.2f}",
                f"{results.force_total[i]:.2f}"
            ])
    
    return filepath


def generate_summary_text(
    vehicle: VehicleParams,
    results: SimulationResults,
    cycle_name: str,
    cycle_filepath: str
) -> str:
    """Generate summary text for console and file output."""
    
    # Calculate values in both units
    peak_traction_kw = results.peak_power_traction / 1000
    peak_traction_hp = results.peak_power_traction * W_TO_HP
    peak_regen_kw = results.peak_power_regen / 1000
    peak_regen_hp = results.peak_power_regen * W_TO_HP
    avg_power_kw = results.average_power / 1000
    avg_power_hp = results.average_power * W_TO_HP
    total_energy_kwh = results.total_energy / 3.6e6
    total_energy_mj = results.total_energy / 1e6
    traction_energy_kwh = results.traction_energy / 3.6e6
    regen_energy_kwh = results.regen_energy / 3.6e6
    
    duration = results.time[-1] - results.time[0]
    max_speed_mps = np.max(results.speed)
    max_speed_mph = max_speed_mps * MPS_TO_MPH
    avg_speed_mps = np.mean(results.speed)
    avg_speed_mph = avg_speed_mps * MPS_TO_MPH
    
    summary = f"""
{'='*70}
ROAD LOAD SIMULATION RESULTS
{'='*70}

Drive Cycle: {cycle_name}
Source File: {cycle_filepath}
Simulation Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

{'-'*70}
VEHICLE PARAMETERS
{'-'*70}
{vehicle}

{'-'*70}
DRIVE CYCLE STATISTICS
{'-'*70}
  Duration: {duration:.1f} s ({duration/60:.2f} min)
  Max Speed: {max_speed_mps:.2f} m/s ({max_speed_mph:.1f} mph)
  Avg Speed: {avg_speed_mps:.2f} m/s ({avg_speed_mph:.1f} mph)
  Grade Range: {np.min(results.grade):.1f}% to {np.max(results.grade):.1f}%

{'-'*70}
POWER RESULTS
{'-'*70}
  Peak Traction Power: {peak_traction_kw:.2f} kW ({peak_traction_hp:.1f} hp)
  Peak Regen Power:    {peak_regen_kw:.2f} kW ({peak_regen_hp:.1f} hp)
  Average Power:       {avg_power_kw:.2f} kW ({avg_power_hp:.1f} hp)

{'-'*70}
ENERGY RESULTS
{'-'*70}
  Total Net Energy:    {total_energy_kwh:.4f} kWh ({total_energy_mj:.3f} MJ)
  Traction Energy:     {traction_energy_kwh:.4f} kWh
  Regenerated Energy:  {regen_energy_kwh:.4f} kWh
  Regen Efficiency:    {vehicle.regen_efficiency*100:.1f}%
  Energy Recovery:     {(regen_energy_kwh/traction_energy_kwh*100) if traction_energy_kwh > 0 else 0:.1f}% of traction energy

{'='*70}
"""
    return summary


def save_summary_text(
    summary: str,
    output_dir: str
) -> str:
    """Save summary to text file."""
    filename = "summary.txt"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(summary)
    
    return filepath


def save_summary_html(
    vehicle: VehicleParams,
    results: SimulationResults,
    cycle_name: str,
    cycle_filepath: str,
    output_dir: str,
    plot_filename: str,
    erev_results: Optional[EREVResults] = None,
    secondary_plot_filename: Optional[str] = None
) -> str:
    """Generate and save HTML summary report.

    If `erev_results` is provided (vehicle_class == 'erev'), include generator/fuel/SOC details.
    """
    
    # Calculate values
    peak_traction_kw = results.peak_power_traction / 1000
    peak_traction_hp = results.peak_power_traction * W_TO_HP
    peak_regen_kw = results.peak_power_regen / 1000
    peak_regen_hp = results.peak_power_regen * W_TO_HP
    avg_power_kw = results.average_power / 1000
    avg_power_hp = results.average_power * W_TO_HP
    total_energy_kwh = results.total_energy / 3.6e6
    total_energy_mj = results.total_energy / 1e6
    traction_energy_kwh = results.traction_energy / 3.6e6
    regen_energy_kwh = results.regen_energy / 3.6e6
    
    duration = results.time[-1] - results.time[0]
    max_speed_mps = np.max(results.speed)
    max_speed_mph = max_speed_mps * MPS_TO_MPH
    avg_speed_mps = np.mean(results.speed)
    avg_speed_mph = avg_speed_mps * MPS_TO_MPH
    
    energy_recovery_pct = (regen_energy_kwh/traction_energy_kwh*100) if traction_energy_kwh > 0 else 0
    
    erev_block = ""
    warning_block = ""
    
    if vehicle.vehicle_class == 'erev' and erev_results is not None:
        if erev_results.cycle_failed:
            warning_block = f"""
            <div class="warning-banner">
                <h3>⚠️ SIMULATION FAILED: INSUFFICIENT POWER</h3>
                <p>{erev_results.failure_reason}</p>
                <p>The generator ({vehicle.generator_power_kw} kW) combined with the depleted battery could not meet the road load demand.</p>
            </div>
            """
            
        erev_block = f"""
        <h2>⚡ EREV Details</h2>
        <div class="grid">
            <div class="card energy">
                <h3>EV-Only Miles</h3>
                <div class="value">{erev_results.ev_only_miles:.2f} <span class="unit">mi</span></div>
                <div class="secondary">Generator miles: {erev_results.generator_miles:.2f} mi</div>
            </div>
            <div class="card energy">
                <h3>Generator Energy</h3>
                <div class="value">{erev_results.generator_energy_kwh:.2f} <span class="unit">kWh</span></div>
                <div class="secondary">Runtime: {erev_results.generator_runtime_seconds/60:.1f} min</div>
            </div>
            <div class="card energy">
                <h3>Fuel Used</h3>
                <div class="value">{erev_results.fuel_used_gallons:.3f} <span class="unit">gal</span></div>
                <div class="secondary">Final SOC: {erev_results.final_soc:.1f}% (min {erev_results.min_soc:.1f}%)</div>
            </div>
            <div class="card energy">
                <h3>MPGe</h3>
                <div class="value">{erev_results.mpge:.1f} <span class="unit">MPGe</span></div>
                <div class="secondary">Energy per mile: {erev_results.kwh_per_mile:.3f} kWh/mi</div>
            </div>
        </div>
        """

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Road Load Simulation: {cycle_name}</title>
    <style>
        * {{
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background: #f5f5f5;
        }}
        .container {{
            background: white;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
            padding: 30px;
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 15px;
            margin-bottom: 20px;
        }}
        h2 {{
            color: #34495e;
            margin: 25px 0 15px 0;
            padding-bottom: 10px;
            border-bottom: 1px solid #eee;
        }}
        .meta {{
            color: #7f8c8d;
            font-size: 0.9em;
            margin-bottom: 20px;
        }}
        .grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .card {{
            background: #f8f9fa;
            border-radius: 8px;
            padding: 20px;
            border-left: 4px solid #3498db;
        }}
        .card.power {{
            border-left-color: #e74c3c;
        }}
        .card.energy {{
            border-left-color: #27ae60;
        }}
        .warning-banner {{
            background-color: #fff3cd;
            color: #856404;
            border: 1px solid #ffeeba;
            padding: 15px;
            margin-bottom: 20px;
            border-radius: 5px;
            border-left: 5px solid #ffc107;
        }}
        .warning-banner h3 {{
            margin-top: 0;
            color: #856404;
            border-bottom: none;
        }}
        .card h3 {{
            color: #2c3e50;
            font-size: 0.9em;
            text-transform: uppercase;
            margin-bottom: 10px;
        }}
        .value {{
            font-size: 1.8em;
            font-weight: bold;
            color: #2c3e50;
        }}
        .unit {{
            font-size: 0.5em;
            color: #7f8c8d;
            font-weight: normal;
        }}
        .secondary {{
            color: #95a5a6;
            font-size: 0.9em;
            margin-top: 5px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 15px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #eee;
        }}
        th {{
            background: #f8f9fa;
            font-weight: 600;
            color: #2c3e50;
        }}
        tr:hover {{
            background: #f8f9fa;
        }}
        .plot-container {{
            margin: 30px 0;
            text-align: center;
        }}
        .plot-container img {{
            max-width: 100%;
            border-radius: 8px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        .footer {{
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #eee;
            color: #7f8c8d;
            font-size: 0.85em;
            text-align: center;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🚗 Road Load Simulation Results</h1>
        
        {warning_block}
        
        <div class="meta">
            <strong>Drive Cycle:</strong> {cycle_name} &nbsp;|&nbsp;
            <strong>Date:</strong> {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &nbsp;|&nbsp;
            <strong>Source:</strong> {os.path.basename(cycle_filepath)}
        </div>

        <h2>📊 Key Results</h2>
        <div class="grid">
            <div class="card power">
                <h3>Peak Traction Power</h3>
                <div class="value">{peak_traction_kw:.2f} <span class="unit">kW</span></div>
                <div class="secondary">{peak_traction_hp:.1f} hp</div>
            </div>
            <div class="card power">
                <h3>Peak Regen Power</h3>
                <div class="value">{peak_regen_kw:.2f} <span class="unit">kW</span></div>
                <div class="secondary">{peak_regen_hp:.1f} hp</div>
            </div>
            <div class="card power">
                <h3>Average Power</h3>
                <div class="value">{avg_power_kw:.2f} <span class="unit">kW</span></div>
                <div class="secondary">{avg_power_hp:.1f} hp</div>
            </div>
            <div class="card energy">
                <h3>Total Net Energy</h3>
                <div class="value">{total_energy_kwh:.4f} <span class="unit">kWh</span></div>
                <div class="secondary">{total_energy_mj:.3f} MJ</div>
            </div>
            <div class="card energy">
                <h3>Traction Energy</h3>
                <div class="value">{traction_energy_kwh:.4f} <span class="unit">kWh</span></div>
                <div class="secondary">Positive power only</div>
            </div>
            <div class="card energy">
                <h3>Regenerated Energy</h3>
                <div class="value">{regen_energy_kwh:.4f} <span class="unit">kWh</span></div>
                <div class="secondary">{energy_recovery_pct:.1f}% recovery</div>
            </div>
        </div>

        {erev_block}

        <h2>🚙 Vehicle Parameters</h2>
        <table>
            <tr>
                <th>Parameter</th>
                <th>SI Value</th>
                <th>Imperial Value</th>
            </tr>
            <tr>
                <td>Mass</td>
                <td>{vehicle.mass:.1f} kg</td>
                <td>{vehicle.mass * KG_TO_LB:.1f} lb</td>
            </tr>
            <tr>
                <td>Frontal Area</td>
                <td>{vehicle.frontal_area:.2f} m²</td>
                <td>{vehicle.frontal_area * M2_TO_FT2:.2f} ft²</td>
            </tr>
            <tr>
                <td>Drag Coefficient</td>
                <td colspan="2">{vehicle.drag_coefficient:.3f}</td>
            </tr>
            <tr>
                <td>Rolling Resistance</td>
                <td colspan="2">{vehicle.rolling_resistance:.4f}</td>
            </tr>
            <tr>
                <td>Regen Efficiency</td>
                <td colspan="2">{vehicle.regen_efficiency * 100:.1f}%</td>
            </tr>
        </table>

        <h2>🛣️ Drive Cycle Statistics</h2>
        <table>
            <tr>
                <th>Metric</th>
                <th>SI Value</th>
                <th>Imperial Value</th>
            </tr>
            <tr>
                <td>Duration</td>
                <td>{duration:.1f} s</td>
                <td>{duration/60:.2f} min</td>
            </tr>
            <tr>
                <td>Max Speed</td>
                <td>{max_speed_mps:.2f} m/s</td>
                <td>{max_speed_mph:.1f} mph</td>
            </tr>
            <tr>
                <td>Avg Speed</td>
                <td>{avg_speed_mps:.2f} m/s</td>
                <td>{avg_speed_mph:.1f} mph</td>
            </tr>
            <tr>
                <td>Grade Range</td>
                <td colspan="2">{np.min(results.grade):.1f}% to {np.max(results.grade):.1f}%</td>
            </tr>
        </table>

        <h2>📈 Simulation Plots</h2>
        <div class="plot-container">
            <img src="{plot_filename}" alt="Simulation Plots">
        </div>

        {f'<div class="plot-container"><img src="{secondary_plot_filename}" alt="Additional Plots"></div>' if secondary_plot_filename else ''}

        <div class="footer">
            Generated by Road Load Simulator | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
        </div>
    </div>
</body>
</html>
"""
    
    filename = "report.html"
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    return filepath


# =============================================================================
# Main Simulation Function
# =============================================================================
def run_simulation(
    vehicle: VehicleParams,
    cycle_filepath: str,
    cycle_name: Optional[str] = None,
    speed_unit: str = 'mps',
    output_dir: str = 'outputs'
) -> SimulationResults:
    """
    Run complete road load simulation.
    
    Args:
        vehicle: Vehicle parameters
        cycle_filepath: Path to drive cycle CSV file
        cycle_name: Name for the drive cycle (defaults to filename)
        speed_unit: 'mps' for m/s, 'mph' for miles per hour
        output_dir: Directory for output files
        
    Returns:
        SimulationResults object
    """
    # Get cycle name from filepath if not provided
    if cycle_name is None:
        cycle_name = os.path.splitext(os.path.basename(cycle_filepath))[0]
    
    # Generate timestamp for file naming
    timestamp = datetime.now().strftime('%Y-%m-%d_%H%M%S')
    
    # Create output directory with run-specific subfolder
    run_output_dir = create_output_directory(output_dir, cycle_name, timestamp)
    
    # Load drive cycle
    print(f"\nLoading drive cycle: {cycle_filepath}")
    cycle = load_drive_cycle(cycle_filepath, speed_unit)
    print(f"  Loaded {len(cycle)} data points")
    
    # Run simulation
    print("Running road load simulation...")
    results = calculate_road_load(vehicle, cycle)
    
    # Generate summary
    summary = generate_summary_text(vehicle, results, cycle_name, cycle_filepath)
    
    # Print to console
    print(summary)
    
    # Save outputs
    print(f"Saving outputs to '{run_output_dir}/'...")
    
    # Save summary text
    txt_path = save_summary_text(summary, run_output_dir)
    print(f"  ✓ Summary: {os.path.basename(txt_path)}")
    
    # Generate and save plots
    plot_path = generate_plots(results, cycle_name, run_output_dir)
    plot_filename = os.path.basename(plot_path)
    print(f"  ✓ Plots: {plot_filename}")
    
    # Save time-series CSV
    csv_path = save_timeseries_csv(results, run_output_dir)
    print(f"  ✓ Time-series: {os.path.basename(csv_path)}")
    
    # Save HTML report
    html_path = save_summary_html(
        vehicle, results, cycle_name, cycle_filepath,
        run_output_dir, plot_filename
    )
    print(f"  ✓ HTML Report: {os.path.basename(html_path)}")
    
    print(f"\nSimulation complete!")
    
    return results


# =============================================================================
# Example Usage / Main Entry Point
# =============================================================================
if __name__ == "__main__":
    # Example vehicle parameters (Tesla Model 3-like)
    vehicle = VehicleParams(
        mass=1847,              # kg
        frontal_area=2.22,      # m²
        drag_coefficient=0.23,  # Cd
        rolling_resistance=0.01,  # Crr
        regen_efficiency=0.75   # 75% regen efficiency
    )
    
    # Path to drive cycle CSV
    # Expected format: time,speed,grade
    # Speed in m/s (or set speed_unit='mph' for mph)
    cycle_file = "drive_cycles/UDDS.csv"
    
    # Check if example file exists
    if not os.path.exists(cycle_file):
        print(f"Example drive cycle not found: {cycle_file}")
        print("\nPlease create a CSV file with columns: time,speed,grade")
        print("  - time: Time in seconds")
        print("  - speed: Speed in m/s (or mph with speed_unit='mph')")
        print("  - grade: Road grade in percent (e.g., 6 for 6% grade)")
        print("\nExample:")
        print("  time,speed,grade")
        print("  0,0,0")
        print("  1,5.0,0")
        print("  2,10.0,0")
        print("  ...")
    else:
        # Run simulation
        results = run_simulation(
            vehicle=vehicle,
            cycle_filepath=cycle_file,
            cycle_name="UDDS",
            speed_unit='mps',
            output_dir='outputs'
        )


# =============================================================================
# Range Estimation
# =============================================================================
MULTI_CYCLE_SEQUENCE = [
    ('UDDS', 4),           # 4 city cycles
    ('HWFET', 2),          # 2 highway cycles
    ('constant_70mph', 2)  # 2 constant speed cycles
]


def _cycle_battery_energy_and_distance(
    vehicle: VehicleParams,
    cycle: List[DriveCyclePoint]
) -> Tuple[float, float]:
    """Return (net battery energy in J, distance in m) for one BEV drive cycle."""
    results = calculate_road_load(vehicle, cycle)
    dt = np.diff(results.time, prepend=0)
    energy_j = float(np.sum(electrical_power(vehicle, results.power) * dt))
    distance_m = float(np.sum(results.speed * dt))
    if energy_j <= 0:
        raise ValueError(
            "This drive cycle recovers at least as much energy as it uses, "
            "so repeating it never drains the battery."
        )
    return energy_j, distance_m


def estimate_range(
    vehicle: VehicleParams,
    cycle_filepath: str,
    usable_battery_pct: Optional[float] = None
) -> dict:
    """
    Estimate vehicle range by repeating drive cycle until battery is depleted.
    
    Args:
        vehicle: Vehicle parameters including battery capacity
        cycle_filepath: Path to drive cycle CSV file (speed must be in m/s)
        usable_battery_pct: Usable fraction of battery capacity (0-1).
            Defaults to vehicle.usable_battery_pct.
    
    Returns:
        Dictionary with range estimation results:
            - range_miles: Total range in miles
            - range_km: Total range in kilometers
            - energy_per_mile: kWh per mile
            - energy_per_km: kWh per kilometer
            - cycles_completed: Number of full cycles completed
            - final_soc: Final state of charge (%)
    """
    if usable_battery_pct is None:
        usable_battery_pct = vehicle.usable_battery_pct / 100.0
    
    usable_battery_j = vehicle.battery_capacity * usable_battery_pct * 3.6e6  # kWh to J
    cycle_energy_j, cycle_distance_m = _cycle_battery_energy_and_distance(
        vehicle, load_drive_cycle(cycle_filepath)
    )
    
    # The last, partial cycle is prorated by energy
    cycles = usable_battery_j / cycle_energy_j
    total_distance_m = cycles * cycle_distance_m
    
    return {
        **_bev_range_summary(total_distance_m, usable_battery_j, usable_battery_pct),
        'cycles_completed': int(cycles)
    }


def _bev_range_summary(
    distance_m: float,
    energy_j: float,
    usable_battery_pct: float
) -> dict:
    """Convert BEV range totals to the reported units."""
    range_miles = distance_m / 1609.34
    range_km = distance_m / 1000.0
    energy_kwh = energy_j / 3.6e6
    return {
        'range_miles': range_miles,
        'range_km': range_km,
        'energy_per_mile': energy_kwh / range_miles if range_miles > 0 else 0,
        'energy_per_km': energy_kwh / range_km if range_km > 0 else 0,
        'energy_used_kwh': energy_kwh,
        'final_soc': (1 - usable_battery_pct) * 100  # Remaining unusable portion
    }


def estimate_range_multi_cycle(
    vehicle: VehicleParams,
    usable_battery_pct: Optional[float] = None
) -> dict:
    """
    Estimate vehicle range using EPA multi-cycle test.
    Consists of 4 city cycles (UDDS), 2 highway cycles (HWFET), and 2 constant speed cycles.
    
    Args:
        vehicle: Vehicle parameters including battery capacity
        usable_battery_pct: Usable fraction of battery capacity (0-1).
            Defaults to vehicle.usable_battery_pct.
        
    Returns:
        Dictionary with range estimation results:
            - range_miles: Total range in miles
            - range_km: Total range in kilometers
            - energy_per_mile: kWh per mile
            - energy_per_km: kWh per kilometer
            - total_cycles: Total number of multi-cycle sequences completed
            - final_soc: Final state of charge (%)
            - cycle_breakdown: Details for each cycle type
    """
    if usable_battery_pct is None:
        usable_battery_pct = vehicle.usable_battery_pct / 100.0
    
    cycle_totals = {
        name: _cycle_battery_energy_and_distance(
            vehicle, load_drive_cycle(os.path.join('drive_cycles', f'{name}.csv'))
        )
        for name, _ in MULTI_CYCLE_SEQUENCE
    }
    
    usable_battery_j = vehicle.battery_capacity * usable_battery_pct * 3.6e6  # kWh to J
    remaining_j = usable_battery_j
    total_distance_m = 0.0
    total_multi_cycles = 0
    cycle_breakdown = {name: {'count': 0, 'distance_mi': 0, 'energy_kwh': 0} 
                       for name, _ in MULTI_CYCLE_SEQUENCE}
    
    while remaining_j > 0:
        for name in (n for n, count in MULTI_CYCLE_SEQUENCE for _ in range(count)):
            cycle_energy_j, cycle_distance_m = cycle_totals[name]
            fraction = min(1.0, remaining_j / cycle_energy_j)
            
            total_distance_m += cycle_distance_m * fraction
            cycle_breakdown[name]['distance_mi'] += cycle_distance_m * fraction / 1609.34
            cycle_breakdown[name]['energy_kwh'] += cycle_energy_j * fraction / 3.6e6
            
            if fraction < 1.0:
                remaining_j = 0.0
                break
            cycle_breakdown[name]['count'] += 1
            remaining_j -= cycle_energy_j
        else:
            total_multi_cycles += 1
    
    return {
        **_bev_range_summary(total_distance_m, usable_battery_j, usable_battery_pct),
        'total_cycles': total_multi_cycles,
        'cycle_breakdown': cycle_breakdown
    }


# =============================================================================
# Gasoline Vehicle Simulation
# =============================================================================


def simulate_gasoline(
    vehicle: VehicleParams,
    cycle_filepath: str
) -> dict:
    """
    Simulate a gasoline vehicle over a drive cycle.
    Uses simple MPG-based fuel consumption calculation.
    
    Args:
        vehicle: Vehicle parameters with fuel_economy_mpg set
        cycle_filepath: Path to drive cycle CSV file (speed must be in m/s)
    
    Returns:
        Dictionary with simulation results:
            - distance_miles: Total distance traveled
            - fuel_used_gallons: Fuel consumed
            - mpg_achieved: Actual MPG for this cycle
            - range_miles: Estimated range from full tank
    """
    # Load and run the base simulation (cycle in m/s)
    cycle = load_drive_cycle(cycle_filepath)
    results = calculate_road_load(vehicle, cycle)
    
    # Calculate distance
    dt = np.diff(results.time, prepend=0)
    distance_m = np.sum(results.speed * dt)
    distance_miles = distance_m / 1609.34
    
    # Calculate fuel consumption based on MPG
    fuel_used_gallons = distance_miles / vehicle.fuel_economy_mpg
    
    # Calculate range from full tank
    range_miles = vehicle.fuel_tank_gallons * vehicle.fuel_economy_mpg
    
    return {
        'distance_miles': distance_miles,
        'fuel_used_gallons': fuel_used_gallons,
        'mpg_achieved': vehicle.fuel_economy_mpg,  # For simple model, same as input
        'range_miles': range_miles,
        'fuel_remaining_gallons': vehicle.fuel_tank_gallons - fuel_used_gallons
    }


# =============================================================================
# EREV (Extended Range Electric Vehicle) Simulation
# =============================================================================

@dataclass
class EREVResults:
    """Results from EREV simulation."""
    # Distance tracking
    total_distance_miles: float
    ev_only_miles: float
    generator_miles: float
    
    # Energy tracking
    battery_energy_used_kwh: float
    fuel_used_gallons: float
    
    # SOC tracking
    starting_soc: float
    final_soc: float
    min_soc: float
    max_soc: float
    soc_timeline: np.ndarray  # SOC at each timestep
    
    # Generator tracking
    generator_runtime_seconds: float
    generator_energy_kwh: float
    generator_output_kw: np.ndarray  # generator output over time
    generator_on_flags: np.ndarray  # bool/int flag for generator state
    fuel_remaining_gal: np.ndarray  # fuel remaining over time
    distance_miles_trace: np.ndarray  # cumulative distance for plotting
    time_trace: np.ndarray  # time trace matching SOC timeline
    
    # Power deficit tracking
    power_deficit_count: int
    max_power_deficit_kw: float
    power_deficit_events: List[dict]  # List of {time, demand_kw, available_kw, deficit_kw}
    
    # Efficiency metrics
    mpge: float  # Miles per gallon equivalent
    kwh_per_mile: float

    # Failure tracking
    cycle_failed: bool = False
    failure_reason: str = ""


@dataclass
class _ErevStep:
    """Outcome of one timestep of the EREV powertrain."""
    fraction: float  # share of the step's distance covered (<1 = out of energy)
    duration: float  # seconds; longer than the cycle's step when power-limited
    generator_w: float  # average generator output while driving this step
    shortfall_w: float  # demand that battery and generator could not meet


class _ErevPowertrain:
    """
    Battery, generator and fuel state for an EREV.
    
    Every EREV simulation steps through this class, so they share one energy balance:
        fuel energy + battery energy = electrical demand + charging losses
    
    Power is measured on the electrical bus. The generator and the battery both
    feed the motor, so both pay drivetrain losses.
    
    SOC is a percentage of total battery capacity. The bottom
    (100 - usable_battery_pct)% is reserved.
    """
    
    GASOLINE_DENSITY_G_PER_GALLON = 2834.0
    
    def __init__(self, vehicle: VehicleParams, starting_soc: float, load_following: bool):
        """
        Args:
            vehicle: Vehicle parameters with EREV fields set
            starting_soc: Initial state of charge (%)
            load_following: If True, 'blended' mode also assists on high demand and
                'hold' mode matches demand. If False, the generator only runs at
                full power.
        """
        self.vehicle = vehicle
        self.load_following = load_following
        
        self.capacity_j = vehicle.battery_capacity * 3.6e6
        self.soc = min(max(starting_soc, 0.0), 100.0)
        self.starting_soc = self.soc
        reserve_pct = max(0.0, 100.0 - vehicle.usable_battery_pct)
        # Allow starting below the reserve without clamping upward
        self.min_soc = min(self.soc, reserve_pct)
        
        # Convert customer-visible SOC thresholds to absolute SOC
        # (customer sees 0% at the reserve and 100% at 100% absolute)
        self.sustain_on_pct = reserve_pct + vehicle.usable_battery_pct * vehicle.soc_sustain_pct / 100.0
        self.sustain_off_pct = min(100.0, self.sustain_on_pct + 2.0)
        self.blended_pct = reserve_pct + vehicle.usable_battery_pct * vehicle.soc_blended_threshold_pct / 100.0
        self.generator_latched = False
        
        self.generator_max_w = vehicle.generator_power_kw * 1000.0
        # BSFC in g/kWh -> gallons per Joule of generator output
        self.gallons_per_j = vehicle.bsfc_g_kwh / 3.6e6 / self.GASOLINE_DENSITY_G_PER_GALLON
        self.fuel_gallons = vehicle.fuel_tank_gallons
        self.generator_energy_j = 0.0
    
    @property
    def battery_energy_used_j(self) -> float:
        """Net energy taken from the battery since the start."""
        return (self.starting_soc - self.soc) / 100.0 * self.capacity_j
    
    @property
    def fuel_used_gallons(self) -> float:
        return self.vehicle.fuel_tank_gallons - self.fuel_gallons
    
    def _generator_command_w(self, demand_w: float) -> float:
        """Generator output requested by the operating mode for a positive demand."""
        mode = self.vehicle.erev_mode
        
        if mode == 'charge_depleting':
            # Latch on below the sustain threshold; release after recovering a small band
            if self.generator_latched:
                self.generator_latched = self.soc < self.sustain_off_pct
            else:
                self.generator_latched = self.soc <= self.sustain_on_pct
            return self.generator_max_w if self.generator_latched else 0.0
        
        if mode == 'blended':
            if self.soc <= self.blended_pct:
                return self.generator_max_w
            if self.load_following and demand_w > self.generator_max_w * 0.8:
                return min(demand_w * 0.5, self.generator_max_w)
            return 0.0
        
        if mode == 'hold':
            return min(demand_w, self.generator_max_w) if self.load_following else self.generator_max_w
        
        return 0.0
    
    def step(self, demand_w: float, dt: float) -> _ErevStep:
        """
        Advance one timestep.
        
        If battery and generator together can't meet the demand, the vehicle slows
        down: the step takes as long as the generator needs to supply its energy.
        That energy is not reduced for the lower speed, so range is conservative.
        
        Args:
            demand_w: Electrical power demand (negative = regen into the battery)
            dt: Timestep in seconds
        """
        if demand_w <= 0:
            self._charge(-demand_w * dt)
            return _ErevStep(1.0, dt, 0.0, 0.0)
        if dt <= 0:
            return _ErevStep(1.0, dt, 0.0, 0.0)
        
        demand_j = demand_w * dt
        battery_j = max(0.0, self.soc - self.min_soc) / 100.0 * self.capacity_j
        fuel_j = self.fuel_gallons / self.gallons_per_j if self.generator_max_w > 0 else 0.0
        
        generator_j = min(self._generator_command_w(demand_w) * dt, fuel_j)
        if generator_j + battery_j < demand_j:
            # Battery is at its floor: the generator has to give all it can
            generator_j = min(self.generator_max_w * dt, fuel_j)
        
        duration = dt
        fraction = 1.0
        shortfall_j = max(0.0, demand_j - generator_j - battery_j)
        if shortfall_j > 1e-6:
            extra_j = min(shortfall_j, fuel_j - generator_j)
            if extra_j > 0:
                duration += extra_j / self.generator_max_w
                generator_j += extra_j
            if extra_j < shortfall_j:
                fraction = (generator_j + battery_j) / demand_j  # out of energy
        
        delivered_j = demand_j * fraction
        if generator_j > delivered_j:
            stored_j = self._charge((generator_j - delivered_j) * self.vehicle.regen_efficiency)
            # A full battery takes no more charge, so the generator throttles back
            generator_j = delivered_j + stored_j / self.vehicle.regen_efficiency
        else:
            self.soc -= (delivered_j - generator_j) / self.capacity_j * 100.0
            self.soc = max(self.soc, self.min_soc)
        
        self.fuel_gallons = max(0.0, self.fuel_gallons - generator_j * self.gallons_per_j)
        self.generator_energy_j += generator_j
        return _ErevStep(fraction, duration, generator_j / duration, shortfall_j / dt)
    
    def _charge(self, energy_j: float) -> float:
        """Store energy in the battery, up to full. Returns the energy stored."""
        stored_j = min(energy_j, (100.0 - self.soc) / 100.0 * self.capacity_j)
        self.soc += stored_j / self.capacity_j * 100.0
        return stored_j


def simulate_erev(
    vehicle: VehicleParams,
    cycle_filepath: str,
    speed_unit: str = 'mps',
    starting_soc: float = 100.0,
    precomputed_results: Optional[SimulationResults] = None
) -> EREVResults:
    """
    Simulate an Extended Range Electric Vehicle over a drive cycle.
    
    Implements three operating modes:
        - charge_depleting: Pure EV until SOC hits sustain threshold, then generator maintains
        - blended: Generator assists when power demand exceeds threshold or SOC below blended threshold
        - hold: Generator maintains starting SOC, battery only covers peaks
    
    Args:
        vehicle: Vehicle parameters with EREV fields set
        cycle_filepath: Path to drive cycle CSV file
        speed_unit: 'mps' or 'mph'
        starting_soc: Initial state of charge (%)
    
    Returns:
        EREVResults with comprehensive simulation data. If the vehicle runs out of
        both battery and fuel, the traces end where it stops.
    """
    if precomputed_results is not None:
        results = precomputed_results
    else:
        results = calculate_road_load(vehicle, load_drive_cycle(cycle_filepath, speed_unit))
    
    demand = electrical_power(vehicle, results.power)
    dt = np.diff(results.time, prepend=0)
    powertrain = _ErevPowertrain(vehicle, starting_soc, load_following=True)
    
    soc_timeline = []
    generator_output_trace = []
    fuel_remaining_trace = []
    distance_miles_trace = []
    time_trace = []
    ev_distance_m = 0.0
    generator_distance_m = 0.0
    generator_runtime_s = 0.0
    cumulative_time = 0.0
    power_deficit_events = []
    ran_out_of_energy = False
    
    for i in range(len(demand)):
        # Traces hold the state at the start of each step
        soc_timeline.append(powertrain.soc)
        fuel_remaining_trace.append(powertrain.fuel_gallons)
        distance_miles_trace.append((ev_distance_m + generator_distance_m) / 1609.34)
        time_trace.append(cumulative_time)
        
        step = powertrain.step(demand[i], dt[i])
        distance_m = results.speed[i] * dt[i] * step.fraction
        cumulative_time += step.duration
        generator_output_trace.append(step.generator_w / 1000.0)
        
        if step.generator_w > 0:
            generator_distance_m += distance_m
            generator_runtime_s += step.duration
        else:
            ev_distance_m += distance_m
        
        if step.shortfall_w > 0:
            power_deficit_events.append({
                'time': results.time[i],
                'demand_kw': demand[i] / 1000.0,
                'available_kw': (demand[i] - step.shortfall_w) / 1000.0,
                'deficit_kw': step.shortfall_w / 1000.0
            })
        if step.fraction < 1.0:
            ran_out_of_energy = True
            break
    
    total_distance_miles = (ev_distance_m + generator_distance_m) / 1609.34
    battery_energy_used_kwh = powertrain.battery_energy_used_j / 3.6e6
    kwh_per_mile, mpge = _erev_efficiency(
        total_distance_miles, battery_energy_used_kwh, powertrain.fuel_used_gallons
    )
    
    max_power_deficit_kw = max([e['deficit_kw'] for e in power_deficit_events], default=0.0)
    failure_reason = ""
    if ran_out_of_energy:
        failure_reason = (
            f"Battery and fuel were both used up after {total_distance_miles:.1f} miles."
        )
    elif power_deficit_events:
        failure_reason = (
            f"Power demand exceeded available power (Generator + Battery) "
            f"while SOC was depleted. Max deficit: {max_power_deficit_kw:.1f} kW. "
            f"Vehicle would lose speed."
        )
    
    return EREVResults(
        total_distance_miles=total_distance_miles,
        ev_only_miles=ev_distance_m / 1609.34,
        generator_miles=generator_distance_m / 1609.34,
        battery_energy_used_kwh=battery_energy_used_kwh,
        fuel_used_gallons=powertrain.fuel_used_gallons,
        starting_soc=powertrain.starting_soc,
        final_soc=powertrain.soc,
        min_soc=min(soc_timeline + [powertrain.soc]),
        max_soc=max(soc_timeline + [powertrain.soc]),
        soc_timeline=np.array(soc_timeline),
        generator_runtime_seconds=generator_runtime_s,
        generator_energy_kwh=powertrain.generator_energy_j / 3.6e6,
        power_deficit_count=len(power_deficit_events),
        max_power_deficit_kw=max_power_deficit_kw,
        power_deficit_events=power_deficit_events,
        mpge=mpge,
        kwh_per_mile=kwh_per_mile,
        generator_output_kw=np.array(generator_output_trace),
        generator_on_flags=(np.array(generator_output_trace) > 0).astype(int),
        fuel_remaining_gal=np.array(fuel_remaining_trace),
        distance_miles_trace=np.array(distance_miles_trace),
        time_trace=np.array(time_trace),
        cycle_failed=bool(power_deficit_events),
        failure_reason=failure_reason
    )


def _erev_efficiency(
    distance_miles: float,
    battery_energy_kwh: float,
    fuel_gallons: float
) -> Tuple[float, float]:
    """Return (kWh per mile, MPGe) from net battery energy plus fuel energy."""
    total_energy_kwh = battery_energy_kwh + fuel_gallons * GASOLINE_ENERGY_KWH_PER_GALLON
    if distance_miles <= 0 or total_energy_kwh <= 0:
        return 0.0, 0.0
    kwh_per_mile = total_energy_kwh / distance_miles
    return kwh_per_mile, GASOLINE_ENERGY_KWH_PER_GALLON / kwh_per_mile


def _estimate_erev_range(
    vehicle: VehicleParams,
    cycles: List[Tuple[str, List[DriveCyclePoint]]],
    starting_soc: float
) -> dict:
    """Repeat a list of named cycles until both battery and fuel are used up."""
    loads = {}
    for name, cycle in cycles:
        if name not in loads:
            results = calculate_road_load(vehicle, cycle)
            dt = np.diff(results.time, prepend=0)
            loads[name] = (electrical_power(vehicle, results.power), results.speed * dt, dt)
    
    powertrain = _ErevPowertrain(vehicle, starting_soc, load_following=False)
    soc_trace = []
    generator_output_trace = []
    fuel_remaining_trace = []
    distance_miles_trace = []
    time_trace = []
    cycle_breakdown = {name: {'count': 0, 'distance_mi': 0, 'energy_kwh': 0} for name in loads}
    
    distance_m = 0.0
    power_limited_m = 0.0
    cumulative_time = 0.0
    sequences_completed = 0
    ev_distance_m = None  # set when the generator first starts
    ev_battery_energy_j = None
    out_of_energy = False
    
    max_sequences = 1000  # Safety limit
    while not out_of_energy and sequences_completed < max_sequences:
        sequence_start = (powertrain.soc, powertrain.fuel_gallons)
        
        for name, _ in cycles:
            demand, distances, dt = loads[name]
            cycle_start_m = distance_m
            cycle_start_battery_j = powertrain.battery_energy_used_j
            cycle_start_fuel = powertrain.fuel_gallons
            
            for i in range(len(demand)):
                battery_before_j = powertrain.battery_energy_used_j
                step = powertrain.step(demand[i], dt[i])
                
                if step.generator_w > 0 and ev_distance_m is None:
                    ev_distance_m = distance_m
                    ev_battery_energy_j = battery_before_j
                
                step_distance_m = distances[i] * step.fraction
                distance_m += step_distance_m
                if step.duration > dt[i]:
                    power_limited_m += step_distance_m
                cumulative_time += step.duration
                
                soc_trace.append(powertrain.soc)
                generator_output_trace.append(step.generator_w / 1000.0)
                fuel_remaining_trace.append(powertrain.fuel_gallons)
                distance_miles_trace.append(distance_m / 1609.34)
                time_trace.append(cumulative_time)
                
                if step.fraction < 1.0:
                    out_of_energy = True
                    break
            
            breakdown = cycle_breakdown[name]
            breakdown['distance_mi'] += (distance_m - cycle_start_m) / 1609.34
            breakdown['energy_kwh'] += (
                (powertrain.battery_energy_used_j - cycle_start_battery_j) / 3.6e6
                + (cycle_start_fuel - powertrain.fuel_gallons) * GASOLINE_ENERGY_KWH_PER_GALLON
            )
            if out_of_energy:
                break
            breakdown['count'] += 1
        else:
            sequences_completed += 1
            if powertrain.soc >= sequence_start[0] and powertrain.fuel_gallons >= sequence_start[1]:
                raise ValueError(
                    "This drive cycle recovers at least as much energy as it uses, "
                    "so repeating it never drains the vehicle."
                )
    
    if ev_distance_m is None:  # Generator never started
        ev_distance_m = distance_m
        ev_battery_energy_j = powertrain.battery_energy_used_j
    
    range_miles = distance_m / 1609.34
    ev_only_miles = ev_distance_m / 1609.34
    battery_energy_kwh = powertrain.battery_energy_used_j / 3.6e6
    kwh_per_mile, mpge = _erev_efficiency(
        range_miles, battery_energy_kwh, powertrain.fuel_used_gallons
    )
    
    return {
        'range_miles': range_miles,
        'range_km': distance_m / 1000.0,
        # EV range = miles before the generator first starts; generator range = the rest
        'ev_only_miles': ev_only_miles,
        'generator_miles': range_miles - ev_only_miles,
        'initial_ev_range_miles': ev_only_miles,
        'ev_battery_energy_kwh': ev_battery_energy_j / 3.6e6,
        # Miles driven below the cycle's speed because power ran short
        'power_limited_miles': power_limited_m / 1609.34,
        'battery_energy_kwh': battery_energy_kwh,
        'fuel_used_gallons': powertrain.fuel_used_gallons,
        'final_soc': powertrain.soc,
        'cycles_completed': sequences_completed,
        'mpge': mpge,
        'kwh_per_mile': kwh_per_mile,
        'cycle_breakdown': cycle_breakdown,
        'soc_trace': np.array(soc_trace),
        'generator_output_kw': np.array(generator_output_trace),
        'generator_on_flags': (np.array(generator_output_trace) > 0).astype(int),
        'fuel_remaining_gal': np.array(fuel_remaining_trace),
        'distance_miles_trace': np.array(distance_miles_trace),
        'time_trace': np.array(time_trace)
    }


def estimate_erev_range(
    vehicle: VehicleParams,
    cycle_filepath: str,
    starting_soc: float = 100.0
) -> dict:
    """
    Estimate total range for EREV by running cycles until both battery and fuel are depleted.
    
    When the battery is empty and the generator can't meet the demand, the vehicle
    slows down and the miles are reported as 'power_limited_miles'.
    
    Args:
        vehicle: Vehicle parameters with EREV fields set
        cycle_filepath: Path to drive cycle CSV file (speed must be in m/s)
        starting_soc: Initial state of charge (%)
    
    Returns:
        Dictionary with range estimation results
    """
    result = _estimate_erev_range(
        vehicle, [('cycle', load_drive_cycle(cycle_filepath))], starting_soc
    )
    del result['cycle_breakdown']  # Only meaningful for the multi-cycle test
    return result


def estimate_erev_range_multi_cycle(
    vehicle: VehicleParams,
    starting_soc: float = 100.0
) -> dict:
    """
    Estimate EREV range using EPA multi-cycle test.
    Consists of 4 city cycles (UDDS), 2 highway cycles (HWFET), and 2 constant speed cycles.
    
    Args:
        vehicle: Vehicle parameters with EREV fields set
        starting_soc: Initial state of charge (%)
        
    Returns:
        Same as estimate_erev_range, plus 'cycle_breakdown'. 'cycles_completed'
        counts full sequences.
    """
    cycles = {
        name: load_drive_cycle(os.path.join('drive_cycles', f'{name}.csv'))
        for name, _ in MULTI_CYCLE_SEQUENCE
    }
    sequence = [(name, cycles[name]) for name, count in MULTI_CYCLE_SEQUENCE for _ in range(count)]
    return _estimate_erev_range(vehicle, sequence, starting_soc)
