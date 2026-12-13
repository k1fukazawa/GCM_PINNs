#!/usr/bin/env python3
"""Figure 1 of the paper (schematic of training in an ordinary neural network and in a PINN).
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans'})
NAVY = '#123A71'
BLUE = '#1969BC'
GREEN = '#067C3E'
BT = '#E3EEF9'
GT = '#E1F1E8'
GR = '#F2F4F7'
GE = '#6B7A90'
fig, ax = plt.subplots(figsize=(6.5, 4.3))
ax.set_xlim(0, 200)
ax.set_ylim(0, 132)
ax.axis('off')
fig.subplots_adjust(0, 0, 1, 1)


def box(x, y, w, h, fc, ec, lines, bold=(), color=NAVY, fs=8.6, lw=1.4):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0,rounding_size=1.6', fc=fc, ec=ec, lw=lw))
    n = len(lines)
    for i, t in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (n - 1 - 2 * i) * fs * 0.36, t, ha='center', va='center', fontsize=fs,
                color=color, fontweight='bold' if i in bold else 'normal')


def arr(x0, y0, x1, y1, c=NAVY):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', color=c, lw=1.3, shrinkA=0, shrinkB=0))


def panel(x0, pinn):
    box(x0 + 2, 80, 19, 18, GR, NAVY, ['Input', '$X(t)$'])
    box(x0 + 28, 78, 30, 22, BT, BLUE, ['Neural', 'network $W$'], bold=(0, 1))
    box(x0 + 65, 80, 30, 18, GR, NAVY, ['Output', '$\\hat{X}(t+\\Delta t)$'])
    arr(x0 + 21.5, 89, x0 + 27.5, 89)
    arr(x0 + 58.5, 89, x0 + 64.5, 89)
    box(x0 + 5, 49, 31, 18, GR, GE, ['Truth', '$X(t+\\Delta t)$'])
    w = 43 if not pinn else 40
    box(x0 + 2, 15, w, 22, BT, BLUE, ['Data loss', '$L_{\\mathrm{data}}=\\Vert\\hat{X}-X\\Vert^{2}$'], bold=(0,))
    arr(x0 + 20.5, 48.5, x0 + 20.5, 38, GE)
    arr(x0 + 67, 79.5, x0 + (42 if not pinn else 38.5), 38, BLUE)
    if pinn:
        box(x0 + 62, 46, 33, 20, GT, GREEN, ['Equation', 'residual $R$'], bold=(0, 1))
        box(x0 + 62, 15, 33, 22, GT, GREEN, ['Physics loss', '$L_{\\mathrm{phys}}=\\langle|R|\\rangle$'], bold=(0,))
        arr(x0 + 87, 79.5, x0 + 82, 66.8, GREEN)
        arr(x0 + 78.5, 45.5, x0 + 78.5, 38, GREEN)
        ax.add_patch(FancyBboxPatch((x0 + 2, 104), 93, 13, boxstyle='round,pad=0,rounding_size=1.6', fc=NAVY, ec=NAVY))
        ax.text(x0 + 48.5, 110.5, '$L=L_{\\mathrm{data}}+\\lambda_{\\mathrm{phys}}L_{\\mathrm{phys}}$ (minimized jointly)',
                ha='center', va='center', color='w', fontsize=9)


panel(0, False)
panel(101, True)
ax.plot([99.3, 99.3], [9, 128], color='#C5CCD6', lw=1)
ax.text(49, 124.5, '(a) Neural network', ha='center', va='center', fontsize=10, fontweight='bold', color=NAVY)
ax.text(150, 124.5, '(b) PINN', ha='center', va='center', fontsize=10, fontweight='bold', color=GREEN)
ax.text(49, 5, 'Fits the training data only', ha='center', va='center', fontsize=8.8, color=GE)
ax.text(150, 5, 'Fits the data and the governing equations', ha='center', va='center', fontsize=8.8, color=GE)
os.makedirs('../figs', exist_ok=True)
fig.savefig('../figs/figure1.png', dpi=300)
fig.savefig('../figs/figure1.pdf')
