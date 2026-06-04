import numpy as np
import matplotlib.pyplot as plt
FILE_CROSSX = 'CrossX1D.txt'
FILE_CROSSY = 'CrossY1D.txt'
FILE_2D = 'Twodata.txt'


def read_cross_section(filename, coord_name):
    """Read 1D cross-section irradiance data from Zemax POP output."""
    with open(filename, 'r', encoding='utf-16le') as f:
        lines = f.readlines()

    coords = []
    irradiance = []

    for line in lines:
        line = line.strip()
        # Skip all header lines
        if not line or any(line.startswith(h) for h in [
            'Listing', 'File', 'Title', 'Date', 'Irradiance', 'Beam', 
            'Center', 'Grid', coord_name
        ]):
            continue

        parts = line.split()
        if len(parts) >= 2:
            try:
                coord_val = float(parts[0].replace('XXX', ''))
                i_val = float(parts[1].replace('XXX', ''))
                coords.append(coord_val)
                irradiance.append(i_val)
            except:
                pass

    return np.array(coords), np.array(irradiance)


def read_2d_data(filename):
    """Read 2D irradiance data from Zemax POP output."""
    with open(filename, 'r', encoding='utf-16le') as f:
        lines = f.readlines()

    all_values = []

    for line in lines:
        line = line.strip()
        # Skip all header lines
        if not line or any(line.startswith(h) for h in [
            'Listing', 'File', 'Title', 'Date', 'Total', 'Grid', 'Point',
            'Beam', 'Display', 'Peak', 'Pilot'
        ]):
            continue

        parts = line.split()
        for p in parts:
            try:
                val = float(p.replace('XXX', ''))
                all_values.append(val)
            except:
                pass

    # Reshape to 1024x1024 grid (or closest square)
    n = int(np.sqrt(len(all_values)))
    if len(all_values) >= 1024*1024:
        data = np.array(all_values[:1024*1024]).reshape(1024, 1024)
    else:
        data = np.array(all_values[:n*n]).reshape(n, n)

    return data


print("Reading data files...")
x, ix = read_cross_section(FILE_CROSSX, 'X Coordinate')
y, iy = read_cross_section(FILE_CROSSY, 'Y Coordinate')
I_2D = read_2d_data(FILE_2D)

print(f"  XZ: {len(x)} points, range [{x.min():.2f}, {x.max():.2f}] mm")
print(f"  YZ: {len(y)} points, range [{y.min():.2f}, {y.max():.2f}] mm")
print(f"  2D: {I_2D.shape} grid")

# E-field magnitude: E = sqrt(Irradiance)
# NOTE: These are AUXILIARY UNITS (a.u.), NOT V/mm!
Ex = np.sqrt(ix)          # XZ plane
Ey = np.sqrt(iy)          # YZ plane
E_2D = np.sqrt(I_2D)      # XY plane

# Normalise 2D for display (0 to 1)
E_2D_norm = E_2D / E_2D.max()

print(f"\nE-field (a.u.):")
print(f"  Peak XZ: {Ex.max():.4f} a.u.")
print(f"  Peak YZ: {Ey.max():.4f} a.u.")
print(f"  Peak 2D: {E_2D.max():.4f} a.u.")


def find_beam_waist(coords, e_field):
    """
    Find beam waist as full width where E-field = E_peak / e.
    Returns: (waist_width, left_cross, right_cross, peak, threshold)
    """
    e_peak = e_field.max()
    e_threshold = e_peak / np.e
    peak_idx = np.argmax(e_field)

    # Left side
    left_side = e_field[:peak_idx]
    left_coords = coords[:peak_idx]
    left_above = left_side >= e_threshold

    if np.any(left_above):
        idx = np.where(left_above)[0][0]
        if idx > 0:
            x1, x2 = left_coords[idx-1], left_coords[idx]
            e1, e2 = left_side[idx-1], left_side[idx]
            left_cross = x1 + (e_threshold - e1) * (x2 - x1) / (e2 - e1) if e2 != e1 else x2
        else:
            left_cross = left_coords[0]
    else:
        left_cross = left_coords[0]

    # Right side
    right_side = e_field[peak_idx+1:]
    right_coords = coords[peak_idx+1:]
    right_above = right_side >= e_threshold

    if np.any(right_above):
        idx = np.where(right_above)[0][-1]
        if idx < len(right_coords) - 1:
            x1, x2 = right_coords[idx], right_coords[idx+1]
            e1, e2 = right_side[idx], right_side[idx+1]
            right_cross = x1 + (e_threshold - e1) * (x2 - x1) / (e2 - e1) if e2 != e1 else x1
        else:
            right_cross = right_coords[-1]
    else:
        right_cross = right_coords[-1]

    waist = right_cross - left_cross
    return waist, left_cross, right_cross, e_peak, e_threshold


# Calculate beam waists
waist_x, x_left, x_right, Ex_peak, Ex_thresh = find_beam_waist(x, Ex)
waist_y, y_left, y_right, Ey_peak, Ey_thresh = find_beam_waist(y, Ey)
w0_x = waist_x / 2
w0_y = waist_y / 2

print(f"\n{'='*55}")
print("BEAM WAIST RESULTS")
print(f"{'='*55}")
print(f"XZ Plane:")
print(f"  Full width: {waist_x:.4f} mm")
print(f"  Radius w0:  {w0_x:.4f} mm")
print(f"YZ Plane:")
print(f"  Full width: {waist_y:.4f} mm")
print(f"  Radius w0:  {w0_y:.4f} mm")


lambda_mm = 1.090909  # 1090.909 µm = 275 GHz
z_R_x = np.pi * w0_x**2 / lambda_mm
z_R_y = np.pi * w0_y**2 / lambda_mm

print(f"\n{'='*55}")
print("RAYLEIGH LENGTH")
print(f"{'='*55}")
print(f"Wavelength: {lambda_mm:.4f} mm")
print(f"z_R (XZ): {z_R_x:.4f} mm")
print(f"z_R (YZ): {z_R_y:.4f} mm")
print(f"Average:  {(z_R_x + z_R_y)/2:.4f} mm")
print(f"{'='*55}")


# Create coordinate grids for 2D plot
x_2d = np.linspace(x.min(), x.max(), I_2D.shape[1])
y_2d = np.linspace(y.min(), y.max(), I_2D.shape[0])

# --- FIGURE 1: 2D E-Field XY Plane ---
fig1, ax1 = plt.subplots(figsize=(8, 7))
im1 = ax1.imshow(E_2D_norm, extent=[x_2d.min(), x_2d.max(), y_2d.min(), y_2d.max()], 
                  origin='lower', cmap='hot', aspect='equal', vmin=0, vmax=1)
ax1.set_xlabel('X (mm)', fontsize=14)
ax1.set_ylabel('Y (mm)', fontsize=14)
ax1.set_title('2-D Electric Field Distribution at Focal Plane (XY)', fontsize=14, fontweight='bold')
cbar1 = plt.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
cbar1.set_label('|E| (normalised, a.u.)', fontsize=12)
cbar1.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
ax1.set_xlim(-25, 25)
ax1.set_ylim(-25, 25)
ax1.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('fig1_2D_XY.png', dpi=200, bbox_inches='tight')
plt.show()
print("Figure 1: 2D XY E-Field displayed")

# --- FIGURE 2: 1D E-Field XZ Plane ---
fig2, ax2 = plt.subplots(figsize=(10, 6))
ax2.plot(x, Ex, 'b-', linewidth=1.5, label='|E| (a.u.)')
ax2.axhline(y=Ex_thresh, color='r', linestyle='--', linewidth=1.5, 
            label=f'$E_{{max}}/e$ = {Ex_thresh:.3f} a.u.')
ax2.axvline(x=x_left, color='g', linestyle=':', linewidth=1.5, 
            label=f'Waist edge: {x_left:.3f} mm')
ax2.axvline(x=x_right, color='g', linestyle=':', linewidth=1.5)
ax2.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.5)
ax2.fill_between(x, 0, Ex, where=(Ex >= Ex_thresh), alpha=0.3, color='yellow', 
                  label=f'Waist = {waist_x:.3f} mm')
ax2.set_xlabel('X (mm)', fontsize=14)
ax2.set_ylabel('|E| (a.u.)', fontsize=14)
ax2.set_title('1D E-Field Distribution (XZ Plane)', fontsize=14, fontweight='bold')
ax2.legend(fontsize=10, loc='upper right')
ax2.set_xlim(-10, 10)
ax2.grid(True, alpha=0.3)
ax2.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('fig2_1D_XZ.png', dpi=200, bbox_inches='tight')
plt.show()
print("Figure 2: 1D XZ E-Field displayed")

# --- FIGURE 3: 1D E-Field YZ Plane ---
fig3, ax3 = plt.subplots(figsize=(10, 6))
ax3.plot(y, Ey, 'b-', linewidth=1.5, label='|E| (a.u.)')
ax3.axhline(y=Ey_thresh, color='r', linestyle='--', linewidth=1.5, 
            label=f'$E_{{max}}/e$ = {Ey_thresh:.3f} a.u.')
ax3.axvline(x=y_left, color='g', linestyle=':', linewidth=1.5, 
            label=f'Waist edge: {y_left:.3f} mm')
ax3.axvline(x=y_right, color='g', linestyle=':', linewidth=1.5)
ax3.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.5)
ax3.fill_between(y, 0, Ey, where=(Ey >= Ey_thresh), alpha=0.3, color='yellow', 
                  label=f'Waist = {waist_y:.3f} mm')
ax3.set_xlabel('Y (mm)', fontsize=14)
ax3.set_ylabel('|E| (a.u.)', fontsize=14)
ax3.set_title('1D E-Field Distribution (YZ Plane)', fontsize=14, fontweight='bold')
ax3.legend(fontsize=10, loc='upper right')
ax3.set_xlim(-10, 10)
ax3.grid(True, alpha=0.3)
ax3.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('fig3_1D_YZ.png', dpi=200, bbox_inches='tight')
plt.show()
print("Figure 3: 1D YZ E-Field displayed")

# --- FIGURE 4: 1D E-Field XY Cross-sections ---
fig4, ax4 = plt.subplots(figsize=(10, 6))
center_idx = E_2D.shape[0] // 2
E_center_x = E_2D[center_idx, :]
E_center_y = E_2D[:, center_idx]
ax4.plot(x_2d, E_center_x, 'b-', linewidth=1.5, label='Along X (Y=0)')
ax4.plot(y_2d, E_center_y, 'r--', linewidth=1.5, label='Along Y (X=0)')
ax4.set_xlabel('Position (mm)', fontsize=14)
ax4.set_ylabel('|E| (a.u.)', fontsize=14)
ax4.set_title('1D E-Field Cross-sections in XY Plane', fontsize=14, fontweight='bold')
ax4.legend(fontsize=12, loc='upper right')
ax4.set_xlim(-10, 10)
ax4.grid(True, alpha=0.3)
ax4.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('fig4_1D_XY_cross.png', dpi=200, bbox_inches='tight')
plt.show()
print("Figure 4: 1D XY cross-sections displayed")

# --- FIGURE 5: Beam Waist XZ (Zoomed) ---
fig5, ax5 = plt.subplots(figsize=(10, 7))
zoom = 5
mask_x = (x >= -zoom) & (x <= zoom)
ax5.plot(x[mask_x], Ex[mask_x], 'b-', linewidth=2.5, label='|E| (a.u.)')
ax5.axhline(y=Ex_thresh, color='r', linestyle='--', linewidth=2, 
            label=f'$E_{{max}}/e$ = {Ex_thresh:.3f} a.u.')
ax5.axvline(x=x_left, color='g', linestyle=':', linewidth=2)
ax5.axvline(x=x_right, color='g', linestyle=':', linewidth=2)
ax5.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.5)
ax5.fill_between(x[mask_x], 0, Ex[mask_x], where=(Ex[mask_x] >= Ex_thresh), 
                  alpha=0.3, color='yellow', label='Waist region')
annotation_x = (f'Beam Waist (XZ)\n'
                f'Full width: {waist_x:.3f} mm\n'
                f'Radius $w_0$: {w0_x:.3f} mm\n'
                f'$E_{{max}}$: {Ex_peak:.3f} a.u.\n'
                f'$E_{{max}}/e$: {Ex_thresh:.3f} a.u.')
ax5.annotate(annotation_x, xy=(0.02, 0.65), xycoords='axes fraction', 
             fontsize=12, ha='left', va='top',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.9, edgecolor='black'))
ax5.set_xlabel('X (mm)', fontsize=14)
ax5.set_ylabel('|E| (a.u.)', fontsize=14)
ax5.set_title('Beam Waist in XZ Plane', fontsize=14, fontweight='bold')
ax5.legend(fontsize=11, loc='upper right')
ax5.grid(True, alpha=0.3)
ax5.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('fig5_waist_XZ.png', dpi=200, bbox_inches='tight')
plt.show()
print("Figure 5: Beam waist XZ displayed")

# --- FIGURE 6: Beam Waist YZ (Zoomed) ---
fig6, ax6 = plt.subplots(figsize=(10, 7))
mask_y = (y >= -zoom) & (y <= zoom)
ax6.plot(y[mask_y], Ey[mask_y], 'b-', linewidth=2.5, label='|E| (a.u.)')
ax6.axhline(y=Ey_thresh, color='r', linestyle='--', linewidth=2, 
            label=f'$E_{{max}}/e$ = {Ey_thresh:.3f} a.u.')
ax6.axvline(x=y_left, color='g', linestyle=':', linewidth=2)
ax6.axvline(x=y_right, color='g', linestyle=':', linewidth=2)
ax6.axvline(x=0, color='k', linestyle='-', linewidth=0.5, alpha=0.5)
ax6.fill_between(y[mask_y], 0, Ey[mask_y], where=(Ey[mask_y] >= Ey_thresh), 
                  alpha=0.3, color='yellow', label='Waist region')
annotation_y = (f'Beam Waist (YZ)\n'
                f'Full width: {waist_y:.3f} mm\n'
                f'Radius $w_0$: {w0_y:.3f} mm\n'
                f'$E_{{max}}$: {Ey_peak:.3f} a.u.\n'
                f'$E_{{max}}/e$: {Ey_thresh:.3f} a.u.')
ax6.annotate(annotation_y, xy=(0.02, 0.65), xycoords='axes fraction', 
             fontsize=12, ha='left', va='top',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='wheat', alpha=0.9, edgecolor='black'))
ax6.set_xlabel('Y (mm)', fontsize=14)
ax6.set_ylabel('|E| (a.u.)', fontsize=14)
ax6.set_title('Beam Waist in YZ Plane', fontsize=14, fontweight='bold')
ax6.legend(fontsize=11, loc='upper right')
ax6.grid(True, alpha=0.3)
ax6.tick_params(labelsize=12)
plt.tight_layout()
plt.savefig('fig6_waist_YZ.png', dpi=200, bbox_inches='tight')
plt.show()
print("Figure 6: Beam waist YZ displayed")

print("\n" + "="*55)
print("All 6 figures displayed in separate windows!")
print("PNG files saved in the script folder.")
print("="*55)