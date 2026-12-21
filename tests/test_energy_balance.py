"""Energy accounting checks for the road load simulator. Run with: python -m pytest"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import road_load_simulator as sim


@pytest.fixture(autouse=True)
def in_repo_root(monkeypatch):
    """The multi-cycle tests load drive_cycles/ relative to the repo root."""
    monkeypatch.chdir(ROOT)


def bev(**overrides):
    params = dict(mass=1828, frontal_area=2.22, drag_coefficient=0.219, rolling_resistance=0.008,
                  regen_efficiency=0.88, drivetrain_efficiency=0.9, auxiliary_power=350,
                  battery_capacity=82, usable_battery_pct=90)
    return sim.VehicleParams(**{**params, **overrides})


def erev(**overrides):
    params = dict(mass=3405, frontal_area=2.88, drag_coefficient=0.34, rolling_resistance=0.011,
                  vehicle_class='erev', regen_efficiency=0.85, drivetrain_efficiency=0.87,
                  auxiliary_power=1500, battery_capacity=92, usable_battery_pct=76,
                  generator_power_kw=130, fuel_tank_gallons=27, bsfc_g_kwh=270, erev_mode='blended')
    return sim.VehicleParams(**{**params, **overrides})


def livestock_trailer(**overrides):
    return erev(**{**dict(mass=5875, frontal_area=7.0, drag_coefficient=1.0, rolling_resistance=0.015,
                          drivetrain_efficiency=0.9, battery_capacity=70, usable_battery_pct=100,
                          generator_power_kw=100, bsfc_g_kwh=225, fuel_tank_gallons=15), **overrides})


def cycle_file(name):
    return f'drive_cycles/{name}.csv'


def write_cycle(path, speed, grade, seconds=600):
    rows = '\n'.join(f'{t},{speed},{grade}' for t in range(seconds + 1))
    path.write_text(f'time,speed,grade\n{rows}\n')
    return str(path)


def fuel_electric_kwh(vehicle, gallons):
    return gallons * 2834.0 / vehicle.bsfc_g_kwh


# --- BEV range -------------------------------------------------------------

def test_regen_extends_bev_range():
    with_regen = sim.estimate_range(bev(regen_efficiency=0.88), cycle_file('UDDS'))
    without = sim.estimate_range(bev(regen_efficiency=0.0), cycle_file('UDDS'))
    assert with_regen['range_miles'] > without['range_miles'] * 1.2


def test_bev_range_matches_hand_calculation_at_steady_speed():
    vehicle = bev()
    speed = 31.29
    force = (0.5 * 1.225 * 0.219 * 2.22 * speed**2) + 0.008 * 1828 * 9.81
    kw = (force * speed + 350) / 0.9 / 1000
    expected_miles = 82 * 0.9 / kw * speed * 3600 / 1609.34
    result = sim.estimate_range(vehicle, cycle_file('constant_70mph'))
    assert result['range_miles'] == pytest.approx(expected_miles, rel=1e-3)


def test_bev_range_uses_vehicle_usable_battery():
    small = sim.estimate_range(bev(usable_battery_pct=50), cycle_file('HWFET'))
    large = sim.estimate_range(bev(usable_battery_pct=100), cycle_file('HWFET'))
    assert large['range_miles'] == pytest.approx(2 * small['range_miles'])


def test_bev_multi_cycle_breakdown_adds_up():
    result = sim.estimate_range_multi_cycle(bev())
    parts = result['cycle_breakdown'].values()
    assert sum(p['distance_mi'] for p in parts) == pytest.approx(result['range_miles'])
    assert sum(p['energy_kwh'] for p in parts) == pytest.approx(82 * 0.9)


def test_downhill_cycle_is_rejected(tmp_path):
    path = write_cycle(tmp_path / 'down.csv', speed=20, grade=-8)
    with pytest.raises(ValueError, match='never drains'):
        sim.estimate_range(bev(), path)
    with pytest.raises(ValueError, match='never drains'):
        sim.estimate_erev_range(erev(), path)


# --- EREV range ------------------------------------------------------------

def test_erev_delivers_full_usable_battery():
    vehicle = erev(generator_power_kw=0, fuel_tank_gallons=0)
    result = sim.estimate_erev_range(vehicle, cycle_file('constant_70mph'))
    assert result['battery_energy_kwh'] == pytest.approx(92 * 0.76)
    assert result['final_soc'] == pytest.approx(24)


@pytest.mark.parametrize('mode', ['charge_depleting', 'blended', 'hold'])
@pytest.mark.parametrize('make', [erev, livestock_trailer])
@pytest.mark.parametrize('cycle', ['highway_75mph', 'US06'])
def test_erev_range_never_exceeds_energy_on_board(mode, make, cycle):
    vehicle = make(erev_mode=mode)
    result = sim.estimate_erev_range(vehicle, cycle_file(cycle))

    load = sim.calculate_road_load(vehicle, sim.load_drive_cycle(cycle_file(cycle)))
    dt = np.diff(load.time, prepend=0)
    kwh = np.sum(sim.electrical_power(vehicle, load.power) * dt) / 3.6e6
    kwh_per_mile = kwh / (np.sum(load.speed * dt) / 1609.34)
    on_board = (vehicle.battery_capacity * vehicle.usable_battery_pct / 100
                + fuel_electric_kwh(vehicle, vehicle.fuel_tank_gallons))
    limit = on_board / kwh_per_mile

    # Slack: the last cycle is cut off partway, so its average demand can differ
    assert result['range_miles'] <= limit * 1.02
    assert result['range_miles'] >= limit * 0.75  # the rest is charging losses
    assert result['fuel_used_gallons'] == pytest.approx(vehicle.fuel_tank_gallons)


def test_heavy_trailer_is_power_limited():
    heavy = sim.estimate_erev_range(livestock_trailer(), cycle_file('highway_75mph'))
    assert heavy['power_limited_miles'] > 0
    assert heavy['range_miles'] < 100
    base = sim.estimate_erev_range(erev(), cycle_file('highway_75mph'))
    assert base['power_limited_miles'] == 0


def test_mpge_counts_generator_charge_once():
    vehicle = erev()
    result = sim.estimate_erev_range(vehicle, cycle_file('highway_75mph'))
    energy = 92 * 0.76 + 27 * sim.GASOLINE_ENERGY_KWH_PER_GALLON
    assert result['mpge'] == pytest.approx(result['range_miles'] / energy * 33.7)


# --- Single-cycle EREV -----------------------------------------------------

@pytest.mark.parametrize('mode', ['charge_depleting', 'blended', 'hold'])
@pytest.mark.parametrize('soc', [24, 40, 100])
def test_single_cycle_creates_no_energy(mode, soc):
    vehicle = erev(erev_mode=mode)
    result = sim.simulate_erev(vehicle, cycle_file('HWFET'), starting_soc=soc)
    load = sim.calculate_road_load(vehicle, sim.load_drive_cycle(cycle_file('HWFET')))
    dt = np.diff(load.time, prepend=0)
    demand = np.sum(sim.electrical_power(vehicle, load.power) * dt) / 3.6e6
    supplied = result.battery_energy_used_kwh + result.generator_energy_kwh
    assert supplied >= demand - 1e-6
    assert result.fuel_used_gallons == pytest.approx(
        result.generator_energy_kwh * vehicle.bsfc_g_kwh / 2834.0)


def test_generator_pays_drivetrain_losses():
    vehicle = erev(erev_mode='hold')
    result = sim.simulate_erev(vehicle, cycle_file('constant_70mph'))
    load = sim.calculate_road_load(vehicle, sim.load_drive_cycle(cycle_file('constant_70mph')))
    assert result.generator_energy_kwh == pytest.approx(load.total_energy / 3.6e6 / 0.87)


def test_running_dry_ends_the_cycle():
    vehicle = erev(fuel_tank_gallons=0.1)
    result = sim.simulate_erev(vehicle, cycle_file('highway_75mph'), starting_soc=30)
    assert result.cycle_failed and 'used up' in result.failure_reason
    assert result.total_distance_miles < 99
    assert result.fuel_used_gallons == pytest.approx(0.1)
    assert len(result.soc_timeline) == len(result.distance_miles_trace)


# --- Air density and helpers ----------------------------------------------

def test_air_density_scales_drag_only():
    cycle = sim.load_drive_cycle(cycle_file('constant_70mph'))
    sea = sim.calculate_road_load(bev(), cycle)
    thin = sim.calculate_road_load(bev(air_density=1.225 * 0.75), cycle)
    assert thin.force_aero == pytest.approx(sea.force_aero * 0.75)
    assert thin.force_rolling == pytest.approx(sea.force_rolling)


def test_standard_atmosphere():
    assert sim.air_density_at_altitude(0) == pytest.approx(1.225, abs=1e-3)
    assert sim.air_density_at_altitude(3000) == pytest.approx(0.9093, abs=1e-3)
    assert sim.air_density_at_altitude(0, temperature_c=35) < 1.15


def test_mph_cycles_are_converted(tmp_path):
    path = write_cycle(tmp_path / 'mph.csv', speed=60, grade=0, seconds=2)
    assert sim.load_drive_cycle(path, 'mph')[0].speed == pytest.approx(26.82, abs=0.01)
    with pytest.raises(ValueError):
        sim.load_drive_cycle(path, 'knots')


def test_run_simulation_writes_a_report(tmp_path):
    sim.run_simulation(bev(), cycle_file('UDDS'), output_dir=str(tmp_path))
    assert list(tmp_path.glob('*/report.html'))


@pytest.mark.parametrize('module, loader', [
    ('ramcharger_generator_study', 'load_ramcharger_presets'),
    ('scout_generator_study', 'load_scout_terra_presets'),
])
def test_studies_find_their_presets(module, loader):
    study = pytest.importorskip(module)
    assert len(getattr(study, loader)()) == 7


def test_min_starting_soc_is_the_tipping_point():
    study = pytest.importorskip('unified_erev_comparison')
    vehicle = livestock_trailer()
    path = cycle_file('davis_dam_charger')
    load = sim.calculate_road_load(vehicle, sim.load_drive_cycle(path))
    minimum = study.find_min_starting_soc(vehicle, path, load)
    assert 0 < minimum < 100
    assert not sim.simulate_erev(vehicle, path, starting_soc=minimum).cycle_failed
    assert sim.simulate_erev(vehicle, path, starting_soc=minimum - 1).cycle_failed
