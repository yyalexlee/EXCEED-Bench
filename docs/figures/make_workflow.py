"""make_workflow.py - draws docs/figures/workflow.png, the EXCEED-Bench workflow shown in the README.

Usage (from the repository root):  python docs/figures/make_workflow.py
"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'workflow.png')
GREEN, GREEN_L = '#1f5c1f', '#8fb08f'
PURPLE, PURPLE_M = '#4e1548', '#9b2c9b'
NAVY, NAVY_L = '#13294b', '#b4bccb'
GRAY, GRAY_L = '#8a8a8a', '#ececec'
_installed = {f.name for f in font_manager.fontManager.ttflist}
plt.rcParams['font.family'] = [f for f in ('Lato', 'Arial', 'DejaVu Sans') if f in _installed] or ['DejaVu Sans']


def box(ax, x, y, w, h, fc, ec, lw=2.0, ls='-', r=1.0, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec, lw=lw, ls=ls,
                                zorder=z))


def txt(ax, x, y, s, size, color='black', weight='normal', ha='center', va='center'):
    ax.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, linespacing=1.15, zorder=5)


def arrow(ax, p0, p1, color='black', ls='-', lw=2.2):
    ax.add_patch(FancyArrowPatch(p0, p1, arrowstyle='-|>', mutation_scale=20, lw=lw, color=color, ls=ls,
                                 shrinkA=0, shrinkB=0, zorder=4))


def badge(ax, x, y, n, color):
    ax.add_patch(plt.Circle((x, y), 1.35, fc=color, ec='white', lw=2, zorder=6))
    ax.text(x, y, str(n), fontsize=15, color='white', fontweight='bold', ha='center', va='center', zorder=7)


def down_triangle(ax, xc, y, w, h, color):
    ax.add_patch(Polygon([(xc - w / 2, y), (xc + w / 2, y), (xc, y - h)], closed=True, fc=color, ec=color, zorder=3))


fig = plt.figure(figsize=(14.0, 7.3))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 101.6)
ax.set_ylim(5.0, 58.0)
ax.axis('off')

W, G = 23.0, 2.8
X = [0.6 + k * (W + G) for k in range(4)]
HY, HH = 47.4, 8.4

# --- header row -------------------------------------------------------------------------------------------------
box(ax, X[0], HY, W, HH, GREEN, GREEN)
txt(ax, X[0] + W / 2, HY + HH / 2, 'Climate Data', 27, 'white', 'bold')
box(ax, X[1], HY, W, HH, PURPLE, PURPLE)
txt(ax, X[1] + W / 2, HY + HH / 2, 'Source Codes', 27, 'white', 'bold')
box(ax, X[2], HY, W, HH, GRAY_L, GRAY, lw=2.2, ls=(0, (1.5, 1.5)))
txt(ax, X[2] + W / 2, HY + 5.3, 'AI/ML Training', 25, '#777777', 'bold')
txt(ax, X[2] + W / 2, HY + 1.8, 'your own model · not in this repo', 13.5, '#6f6f6f')
box(ax, X[3], HY, W, HH, NAVY, NAVY)
txt(ax, X[3] + W / 2, HY + HH / 2, 'Comparison\nPipeline', 24, 'white', 'bold')
badge(ax, X[3] + 0.6, HY + HH - 0.4, 3, NAVY)
for k, lab in ((0, 'feeds'), (1, 'label for')):
    arrow(ax, (X[k] + W, HY + HH / 2), (X[k + 1], HY + HH / 2))
    txt(ax, X[k] + W + G / 2, HY + HH + 1.1, lab, 15)

# --- column 1: data -----------------------------------------------------------------------------------------------
c = X[0] + W / 2
box(ax, X[0], 38.6, W, 7.4, GREEN_L, GREEN, r=0.8)
txt(ax, c, 43.7, 'Reanalyses', 20, 'black', 'bold')
txt(ax, c, 40.4, 'ERA5 · OISST\nGLORYS12 · MSWEP', 14.5)
box(ax, X[0], 30.8, W, 6.8, GREEN_L, GREEN, r=0.8)
txt(ax, c, 35.3, 'Dynamical Models', 20, 'black', 'bold')
txt(ax, c, 32.5, 'ECMWF · GloSea6 · ECCC · HMC', 14)
down_triangle(ax, c, 30.0, 3.4, 2.4, GREEN)
box(ax, X[0], 10.2, W, 16.8, 'white', GREEN, lw=2.6, ls=(0, (4, 2)), r=1.0)
txt(ax, c, 24.4, 'Unified Repository', 20, GREEN, 'bold')
txt(ax, c, 18.4, 'Obs + Fcst + Clim. Stats\nDetected extremes & events\nmaxt2m · prec · sst', 15)
txt(ax, c, 12.6, 'Ready to Use', 17, GREEN, 'bold')

# --- column 2: step 1 ---------------------------------------------------------------------------------------------
SY, ST = 15.0, 44.6
box(ax, X[1], SY, W, ST - SY, 'white', PURPLE_M, lw=2.6)
badge(ax, X[1] + 0.6, ST - 0.4, 1, PURPLE_M)
c = X[1] + W / 2
txt(ax, c, 39.6, 'Label Data\nGenerator', 22, PURPLE, 'bold')
txt(ax, c, 29.6, 'Select variable →\nset threshold →\ngenerate label', 15.5)
txt(ax, c, 19.8, 'Output: binary/value\nextreme labels (netCDF)', 15)

# --- column 3: step 2 ---------------------------------------------------------------------------------------------
box(ax, X[2], SY, W, ST - SY, 'white', PURPLE_M, lw=2.6)
badge(ax, X[2] + 0.6, ST - 0.4, 2, PURPLE_M)
c = X[2] + W / 2
arrow(ax, (c, HY), (c, ST))
txt(ax, c + 0.8, (HY + ST) / 2, 'model output', 14, ha='left')
txt(ax, c, 40.6, 'Model Converter', 22, PURPLE, 'bold')
txt(ax, c, 34.6, 'Any gridded forecast\n(netCDF · GRIB · Zarr)', 15)
txt(ax, c, 28.6, 'Infer format → regrid →\nset climatology', 15)
txt(ax, c, 23.0, 'Week 3 only\n(days 15-21)', 16.5, PURPLE_M, 'bold')
txt(ax, c, 17.6, 'Output: standard\nnetCDF (v1)', 15)

# --- column 4: comparison pipeline --------------------------------------------------------------------------------
c = X[3] + W / 2
stages = (('Upload Forecast', 'Year 2025 ML/AI model output · W3'), ('Set Verification', 'Det./Prob. metrics selection'),
          ('Set Grids/Dates', 'Flexible subsetting'), ('Rank & Visualize', 'Score maps · rankings · report'))
ys = (40.4, 33.8, 27.2, 20.6)
for (title, sub), y in zip(stages, ys):
    box(ax, X[3], y, W, 5.6, NAVY_L, NAVY, lw=1.8, r=0.5)
    txt(ax, c, y + 3.75, title, 18, 'black', 'bold')
    txt(ax, c, y + 1.5, sub, 13.2)
for y in ys[:-1]:
    down_triangle(ax, c, y + 0.05, 2.6, 0.95, NAVY)
xm = X[2] + W + G / 2
ax.plot([X[2] + W, xm, xm], [28.0, 28.0, 43.2], color='black', lw=2.2, zorder=4)
arrow(ax, (xm, 43.2), (X[3], 43.2))
box(ax, X[3], 10.2, W, 8.8, 'white', NAVY, lw=2.6, ls=(0, (4, 2)), r=1.0)
txt(ax, c, 16.4, 'Compare with', 20, NAVY, 'bold')
txt(ax, c, 12.6, 'ECMWF · KMA · ECCC ·\nHMC · Other ML/AI models', 14.5)
ax.plot([c, c], [19.0, 20.6], color=NAVY, lw=2.2, zorder=2)

# data go straight to the comparison
arrow(ax, (X[0] + W, 12.0), (X[3], 12.0), GREEN, ls=(0, (4, 3)))
txt(ax, (X[0] + W + X[3]) / 2, 13.5, 'OBS + dynamical-model data (Zenodo) → compared directly', 15, GREEN)

# --- legend -------------------------------------------------------------------------------------------------------
x = 17.0
for fc, ec, ls, lab, wl in ((GREEN, GREEN, '-', 'Data provided (Zenodo)', 17.2),
                            ('white', PURPLE_M, '-', 'Source codes in this repository', 24.0),
                            (GRAY_L, GRAY, (0, (1.5, 1.5)), 'Your own model', 12.0)):
    box(ax, x, 6.3, 2.2, 1.6, fc, ec, lw=1.8, ls=ls, r=0.2)
    txt(ax, x + 3.0, 7.1, lab, 15, ha='left')
    x += 3.0 + wl + 3.6

fig.savefig(OUT, dpi=200, facecolor='white')
print('saved', OUT)
