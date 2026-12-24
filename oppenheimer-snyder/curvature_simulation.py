
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as mpl_animation

from matplotlib.animation import FuncAnimation
from matplotlib.colors import LinearSegmentedColormap
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

from scipy.optimize import brentq
# ==========================================
# 1. PARAMETRY SIMULACE
# ==========================================

R0 = 4.0
lam = 1

t_max = 20
fps = 50

# Rozměry zobrazované oblasti
L = 8
N = 500

# Časové kroky

# Parametr p
p_values = np.linspace(0, np.pi, 1000)

# Časová závislost
def time_from_p(p):
    return (R0 / 2)**1.5 * (p + np.sin(p))

# Konečný čas
t_max = time_from_p(np.pi)

# Rovnoměrné časové kroky
times = np.linspace(0, t_max, int(t_max * fps))

# Inverze t(p) -> p(t)
p_times = np.array([
    brentq(
        lambda p: time_from_p(p) - t,
        0,
        np.pi
    )
    for t in times
])

# ==========================================
# 2. PROSTOROVÁ MŘÍŽKA
# ==========================================

x = np.linspace(-L, L, N)
y = np.linspace(-L, L, N)

X, Y = np.meshgrid(x, y)

r = np.sqrt(X**2 + Y**2)

# Ochrana proti dělení nulou
r_safe = np.maximum(r, 1e-12)


# ==========================================
# 3. BAREVNÁ ŠKÁLA
# ==========================================

cmap = LinearSegmentedColormap.from_list(
    "black_lightblue",
    [
        "#000000",
        "#1a2835",
        "#345d7a",
        "#76bce5",
        "#c8edff"
    ]
)


# ==========================================
# 4. VNĚJŠÍ OBLAST
# ==========================================

K_out = 48 / r_safe**6

z_out = (2 / np.pi) * np.arctan(K_out)


# ==========================================
# 5. VYKRESLENÍ
# ==========================================

fig, ax = plt.subplots(figsize=(8, 8))

fig.patch.set_facecolor("black")
ax.set_facecolor("black")

ax.set_aspect("equal")
ax.set_xlim(-L, L)
ax.set_ylim(-L, L)

ax.set_xlabel(r"$r\;\cos\varphi$", color="white", fontsize=12)
ax.set_ylabel(r"$r\;\sin\varphi$", color="white", fontsize=12)
ax.tick_params(colors="white")


ax.set_title(
    rf"Spatial distribution of $z$",
    color="white"
)

# Počáteční poloměr
R = R0

# Vnitřní hodnota z
K_in = 60 / R**6
z_in = (2 / np.pi) * np.arctan(K_in)

# Výběr vnitřní a vnější oblasti
z_map = np.where(
    r <= R,
    z_in,
    z_out
)

# Vykreslení celého barevného pole

im = ax.imshow(
    z_map,
    extent=[-L, L, -L, L],
    origin="lower",
    cmap=cmap,
    vmin=0,
    vmax=1,
    interpolation="bilinear",
    zorder=1
)

# Červený obvod kružnice
circle = plt.Circle(
    (0, 0),
    R,
    fill=False,
    color="red",
    linewidth=2.5
)

ax.add_patch(circle)


# Bílá mřížka
grid_lines = []

grid_values = np.linspace(-L, L, 11)

for value in grid_values:

    # Svislá čára
    line = plt.Line2D(
        [value, value],
        [-L, L],
        color="white",
        linewidth=0.4,
        alpha=0.3
    )
    ax.add_line(line)
    grid_lines.append(line)

    # Vodorovná čára
    line = plt.Line2D(
        [-L, L],
        [value, value],
        color="white",
        linewidth=0.4,
        alpha=0.3
    )
    ax.add_line(line)
    grid_lines.append(line)

# ==========================================
# 6. BAREVNÁ ŠKÁLA V ROHU
# ==========================================

fig.subplots_adjust(right=0.85)

cax = fig.add_axes([0.88, 0.25, 0.025, 0.5])

cbar = fig.colorbar(im, cax=cax)
cbar.set_ticks([0, 1])
cbar.set_ticklabels(["0", "1"])
cbar.set_label(r"$z$", color="white")
cbar.ax.tick_params(colors="white")

# ==========================================
# 7. ČASOVÝ POPISEK
# ==========================================

time_text = ax.text(
    0.03,
    0.95,
    "",
    transform=ax.transAxes,
    color="white",
    fontsize=10,
    verticalalignment="top",
    bbox=dict(
        facecolor="black",
        alpha=0.7,
        edgecolor="gray",
        boxstyle="round,pad=0.5"
    ),
    zorder=20
)

# ==========================================
# 8. ANIMACE
# ==========================================

def update(frame):
    
    t = times[frame]
    p = p_times[frame]

    # Přesný parametrický předpis
    R = R0*(1 + np.cos(p)) / 2

    # Vnitřní oblast
    K_in = 60 / R**6
    z_in = (2 / np.pi) * np.arctan(K_in)

    z_map = np.where(
        r <= R,
        z_in,
        z_out
    )

    im.set_data(z_map)
    circle.set_radius(R)

    time_text.set_text(
    rf"$\tau = {t:.1f}\;M$" "\n"
    rf"$R = {R:.1f}\;M$" "\n"
    rf"$z_\mathrm{{in}} = {z_in:.2f}$"
)

    return im, circle, time_text

animation = mpl_animation.FuncAnimation(
    fig,
    update,
    frames=len(times),
    interval=1000/fps,
    blit=True,
    repeat=False
)

# ==========================================
# 9. SPUŠTĚNÍ A EXPORT
# ==========================================

plt.show()

writer = mpl_animation.FFMpegWriter(
    fps=50,
    metadata={"title": "Simulation"},
    bitrate=5000
)

print("Počet snímků:", len(times))
print("Interval mezi snímky:", 1000 / fps, "ms")

animation.save(
    "simulation.mp4",
    writer=writer,
    dpi=150,
    progress_callback=lambda i, n: print(f"Snímek {i+1}/{n}") if i % 50 == 0 else None
)
