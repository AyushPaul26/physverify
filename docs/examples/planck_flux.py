"""Check blackbody exitance against the Stefan-Boltzmann law, with units."""
import numpy as np
from pint import UnitRegistry

from physverify.constants import KNOWN
from physverify.quantities import compare_quantities

u = UnitRegistry()
h = KNOWN["h (Planck)"][0][0] * u.joule * u.second
c = KNOWN["c"][0][0] * u.meter / u.second
k = KNOWN["k_B"][0][0] * u.joule / u.kelvin
sigma = KNOWN["sigma (Stefan-Boltzmann)"][0][0] * u.watt / (u.meter**2 * u.kelvin**4)
temperature = 300 * u.kelvin

# The grid in h*nu/(k*T) avoids nu=0; its upper end captures the exponential tail.
x = np.linspace(1e-6, 60, 6001)
nu = (x * k * temperature / h).to(u.hertz)
wavelength = (c / nu).to(u.meter)
denominator = np.expm1(x)
b_nu = 2 * h * nu**3 / (c**2 * denominator * u.steradian)
b_lambda = 2 * h * c**2 / (wavelength**5 * denominator * u.steradian)


def integrate_over_frequency(radiance):
    dnu = nu[1:] - nu[:-1]
    # Trapezoidal quadrature with units; pi sr is the projected hemisphere.
    return np.pi * u.steradian * np.sum((radiance[:-1] + radiance[1:]) * dnu / 2)


reference = sigma * temperature**4
flux = integrate_over_frequency(b_nu)
correct = compare_quantities(flux, reference)
wrong = compare_quantities(integrate_over_frequency(b_lambda), reference)
assert correct.status == "PASS", correct.message
assert wrong.status == "FAIL" and wrong.message.startswith("different dimensions:"), wrong.message

print(f"per-frequency spectrum: {correct.status} ({flux.to('W/m**2').magnitude:.2f} W/m^2)")
print(f"per-wavelength spectrum integrated over frequency: {wrong.status} ({wrong.message.split(':', 1)[0]})")
