import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
from scipy.signal import lombscargle
import warnings
warnings.filterwarnings('ignore')

index = 1
CSV_FILES = ["51peg_rv.csv", "55cnc_rv.csv", "tauboo_rv.csv"]
STAR_NAMES = ["51 Pegasi", "55 Cancri (HD 75732)", "Tau Boötis"]
STAR_MASSES_SOLAR = [1.11, 0.91, 1.35]
MIN_PERIODS = [1.5, 10, 1.5]
MAX_PERIODS = [20, 20, 20]
ZOOMS = [60, 600, 600]

CSV_FILE        = CSV_FILES[index]
STAR_NAME       = STAR_NAMES[index]
STAR_MASS_SOLAR = STAR_MASSES_SOLAR[index]
PERIOD_MIN      = MIN_PERIODS[index]
PERIOD_MAX      = MAX_PERIODS[index]
ZOOM = ZOOMS[index]  # days to show in raw data plot

REFS_P = [4.23076, 14.65, 3.31245]  # days
REFS_K = [55.94,  71.32, 469.0]       # m/s
REFS_MP = [0.4720, 0.824, 4.13]     # Jupiter masses
REFS_A  = [0.05301, 0.115, 0.049]     # AU

REF_P  = REFS_P[index]
REF_K  = REFS_K[index]
REF_MP = REFS_MP[index]
REF_A  = REFS_A[index]

G     = 6.6743e-11
M_SUN = 1.989e30
M_JUP = 1.898e27
M_STAR = STAR_MASS_SOLAR * M_SUN

data   = np.genfromtxt(CSV_FILE, delimiter=",", skip_header=1)
t      = data[:, 0]
rv     = data[:, 1]
rv_err = data[:, 2]

print(f"Loaded {len(t)} observations of {STAR_NAME}")
print(f"Time span: {t.max()-t.min():.0f} days ({(t.max()-t.min())/365.25:.1f} years)")
print(f"RV range:  {rv.min():.1f} to {rv.max():.1f} m/s")

freqs = np.linspace(1/PERIOD_MAX, 1/PERIOD_MIN, 100000)
power = lombscargle(t, rv - rv.mean(), 2*np.pi*freqs, normalize=False)
P_ls  = 1.0 / freqs[np.argmax(power)]
print(f"\nLomb-Scargle best period: {P_ls:.5f} days  (published: {REF_P:.5f})")

#  CURVE FIT
def rv_model(t, K, P, phi, offset):
    return K * np.sin(2 * np.pi * t / P + phi) + offset

# K_guess = (rv.max() - rv.min()) / 2
# p0      = [K_guess, P_ls, 0.0, rv.mean()]
# bounds  = ([0,   P_ls*0.8, -np.pi, rv.mean()-200],
#            [500, P_ls*1.2,  np.pi, rv.mean()+200])
K_guess  = (rv.max() - rv.min()) / 2
K_max    = (rv.max() - rv.min())
off_span = (rv.max() - rv.min())
p0       = [K_guess, P_ls, 0.0, rv.mean()]
bounds   = ([0,     P_ls*0.8, -np.pi, rv.mean()-off_span],
            [K_max, P_ls*1.2,  np.pi, rv.mean()+off_span])

popt, pcov = curve_fit(rv_model, t, rv, p0=p0, bounds=bounds, sigma=rv_err, absolute_sigma=True, maxfev=10000)
K_fit, P_fit, phi_fit, offset_fit = popt
K_err, P_err = np.sqrt(np.diag(pcov))[:2]
rms = np.sqrt(np.mean((rv - rv_model(t, *popt))**2))

P_sec       = P_fit * 86400.0
Mp_sini_jup = K_fit * M_STAR**(2/3) * (P_sec/(2*np.pi*G))**(1/3) / M_JUP
a_AU        = (G * M_STAR * P_sec**2 / (4*np.pi**2))**(1/3) / 1.496e11

print(f"\nResults vs published:")
print(f"  P  = {P_fit:.5f} d   (ref {REF_P:.5f},  diff {abs(P_fit-REF_P)/REF_P*100:.2f}%)")
print(f"  K  = {K_fit:.3f} m/s (ref {REF_K:.3f},   diff {abs(K_fit-REF_K)/REF_K*100:.2f}%)")
print(f"  Mp = {Mp_sini_jup:.4f} MJ  (ref {REF_MP:.4f},  diff {abs(Mp_sini_jup-REF_MP)/REF_MP*100:.2f}%)")
print(f"  a  = {a_AU:.5f} AU  (ref {REF_A:.5f},  diff {abs(a_AU-REF_A)/REF_A*100:.2f}%)")
print(f"  RMS residual = {rms:.2f} m/s")

fig, ax = plt.subplots(figsize=(10, 5))

ax.errorbar(t, rv, yerr=rv_err, fmt='o', ms=3,
            color='lightsteelblue', ecolor='lightsteelblue',
            capsize=2, alpha=0.4, label=f'All data ({len(t)} points, {(t.max()-t.min())/365.25:.0f} yrs)')

mask = t <= ZOOM
ax.errorbar(t[mask], rv[mask], yerr=rv_err[mask], fmt='o', ms=5,
            color='steelblue', ecolor='steelblue',
            capsize=3, label=f'First {ZOOM} days (highlighted)')
ax.axhline(0, color='gray', lw=1, ls='--')
ax.set_xlabel("Time [days]")
ax.set_ylabel("Radial Velocity [m/s]")
ax.set_title(f"{STAR_NAME} Radial Velocity Measurements")
ax.legend()
plt.tight_layout()
plt.savefig("plot1_raw_data.png", dpi=150)
plt.show()

# Lomb-Scargle Periodogram
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(1.0/freqs, power, color='steelblue', lw=1.2)
ax.axvline(P_ls,  color='tomato', lw=2.5, ls='--',
           label=f'Best period detected: {P_ls:.4f} days')
ax.axvline(REF_P, color='seagreen', lw=2, ls=':',
           label=f'Published period: {REF_P:.5f} days')

# Annotate the peak
peak_power = power.max()
ax.annotate(f'Peak at {P_ls:.4f} days\npower = {peak_power:.3f}',
            xy=(P_ls, peak_power),
            xytext=(P_ls + 1.5, peak_power * 0.85),
            arrowprops=dict(arrowstyle='->', color='tomato'),
            color='tomato', fontsize=10)
ax.set_xlim(PERIOD_MIN, PERIOD_MAX)
ax.set_xlabel("Trial Period [days]")
ax.set_ylabel("Power (goodness of fit)")
ax.set_title(f"{STAR_NAME} Lomb-Scargle Periodogram")
ax.legend()
plt.tight_layout()
plt.savefig("plot2_periodogram.png", dpi=150)
plt.show()

# Curve fit zoomed to first {ZOOM} days
t_zoom  = np.linspace(0, ZOOM, 1000)
rv_zoom = rv_model(t_zoom, *popt)

fig, ax = plt.subplots(figsize=(10, 5))
ax.errorbar(t[mask], rv[mask], yerr=rv_err[mask], fmt='o',
            color='steelblue', ecolor='lightsteelblue',
            ms=6, capsize=3, zorder=5, label='Observations')
ax.plot(t_zoom, rv_zoom, color='tomato', lw=2.5, label=f'Best fit sine  (K={K_fit:.1f} m/s,  P={P_fit:.4f} d,  φ={phi_fit:.3f} rad,  offset={offset_fit:.2f} m/s)')
ax.axhline(0, color='gray', lw=1, ls='--')
ax.set_xlabel("Time [days]")
ax.set_ylabel("Radial Velocity [m/s]")
ax.set_title(f"{STAR_NAME} Sinusoidal Curve Fit (first {ZOOM} days)\n RMS residual = {rms:.1f} m/s")
ax.legend()
plt.tight_layout()
plt.savefig("plot3_curve_fit.png", dpi=150)
plt.show()

# Phase-Folded  (the main result)
phase  = (t % P_fit) / P_fit
sort_i = np.argsort(phase)
# plots phase twice (0→1 and 1→2) to show two full cycles
phase2  = np.concatenate([phase, phase+1])
rv2     = np.concatenate([rv, rv])
err2    = np.concatenate([rv_err, rv_err])
sort2   = np.argsort(phase2)

ph_fine = np.linspace(0, 2, 800)
rv_ph   = rv_model(ph_fine * P_fit, *popt)

fig, ax = plt.subplots(figsize=(10, 5))
ax.errorbar(phase2[sort2], rv2[sort2], yerr=err2[sort2],
            fmt='o', color='steelblue', ecolor='lightsteelblue',
            ms=4, capsize=2, alpha=0.7, label=f'All {len(t)} observations (folded)')
ax.plot(ph_fine, rv_ph, color='tomato', lw=2.5, label='Model')
ax.axhline(0, color='gray', lw=1, ls='--')
ax.axvline(1, color='gray', lw=1, ls=':', alpha=0.5)

ax.annotate('← star approaching\n   (blueshift)', xy=(0.25, -K_fit*0.6), color='steelblue', fontsize=10, ha='center')
ax.annotate('star receding →\n(redshift)', xy=(0.75, K_fit*0.6), color='tomato', fontsize=10, ha='center')

ax.set_xlabel("Phase  (1.0 = one complete orbit)")
ax.set_ylabel("Radial Velocity [m/s]")
ax.set_title(f"{STAR_NAME} Phase-Folded RV Curve  (P = {P_fit:.4f} days)\n" f"All {len(t)} observations collapsed onto a single orbit")
ax.legend(loc='upper right')
plt.tight_layout()
plt.savefig("plot4_phase_folded.png", dpi=150)
plt.show()