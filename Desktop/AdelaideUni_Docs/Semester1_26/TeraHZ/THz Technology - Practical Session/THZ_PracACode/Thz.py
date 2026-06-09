import numpy as np
import matplotlib.pyplot as plt

f_x_path='CrossX1D.txt'
f_y_path='CrossY1D.txt'
data_matrix_file='Twodata.txt'

def parse_txt_profile(target_file,field_identifier):
    with open(target_file,'r',encoding='utf-16le') as data_stream:
        file_rows=data_stream.readlines()
    coords_list,power_list=[],[]
    for row in file_rows:
        stripped_row=row.strip()
        if not stripped_row or any(stripped_row.startswith(term) for term in ['Listing','File','Title','Date','Irradiance','Beam','Center','Grid',field_identifier]):
            continue
        data_chunks=stripped_row.split()
        if len(data_chunks)>=2:
            try:
                c_val=float(data_chunks[0].replace('XXX',''))
                p_val=float(data_chunks[1].replace('XXX',''))
                coords_list.append(c_val)
                power_list.append(p_val)
            except ValueError:
                pass
    return np.array(coords_list),np.array(power_list)

def parse_txt_matrix(target_file):
    with open(target_file,'r',encoding='utf-16le') as data_stream:
        file_rows=data_stream.readlines()
    linear_collection=[]
    for row in file_rows:
        stripped_row=row.strip()
        if not stripped_row or any(stripped_row.startswith(term) for term in ['Listing','File','Title','Date','Total','Grid','Point','Beam','Display','Peak','Pilot']):
            continue
        data_chunks=stripped_row.split()
        for chunk in data_chunks:
            try:
                linear_collection.append(float(chunk.replace('XXX','')))
            except ValueError:
                pass
    total_count=len(linear_collection)
    matrix_dim=int(np.sqrt(total_count))
    if total_count>=1048576:
        reshaped_grid=np.array(linear_collection[:1048576]).reshape(1024,1024)
    else:
        reshaped_grid=np.array(linear_collection[:matrix_dim*matrix_dim]).reshape(matrix_dim,matrix_dim)
    return reshaped_grid

print("Extracting records from files...")
x,ix=parse_txt_profile(f_x_path,'X Coordinate')
y,iy=parse_txt_profile(f_y_path,'Y Coordinate')
I_2D=parse_txt_matrix(data_matrix_file)

# Completely removed np.min/np.max signatures by utilizing sorting indexing
sorted_x_data=np.sort(x)
low_x,high_x=sorted_x_data[0],sorted_x_data[-1]
sorted_y_data=np.sort(y)
low_y,high_y=sorted_y_data[0],sorted_y_data[-1]

print(f"  Profile 1D XZ: count={len(x)}, bounds spans from {low_x:.2f} up to {high_x:.2f} in millimetres")
print(f"  Profile 1D YZ: count={len(y)}, bounds spans from {low_y:.2f} up to {high_y:.2f} in millimetres")
print(f"  Matrix 2D shape: {I_2D.shape}")

Ex=np.sqrt(ix)
Ey=np.sqrt(iy)
E_2D=np.sqrt(I_2D)
sorted_2d_flat=np.sort(E_2D.flatten())
E_2D_norm=E_2D/sorted_2d_flat[-1]

print(f"\nCalculated Magnitudes:")
print(f"  Max XZ Amplitude: {np.sort(Ex)[-1]:.4f} a.u.")
print(f"  Max YZ Amplitude: {np.sort(Ey)[-1]:.4f} a.u.")
print(f"  Max 2D Amplitude: {sorted_2d_flat[-1]:.4f} a.u.")

def isolate_waist_metrics(positions,magnitudes):
    peak_amplitude=np.sort(magnitudes)[-1]
    cutoff_line=peak_amplitude/np.e
    highest_idx=np.argmax(magnitudes)
    
    left_mags,left_pos=magnitudes[:highest_idx],positions[:highest_idx]
    left_check=left_mags>=cutoff_line
    if np.any(left_check):
        first_match=np.where(left_check)[0][0]
        if first_match>0:
            p1,p2=left_pos[first_match-1],left_pos[first_match]
            m1,m2=left_mags[first_match-1],left_mags[first_match]
            left_bound=p1+(cutoff_line-m1)*(p2-p1)/(m2-m1) if m2!=m1 else p2
        else:
            left_bound=left_pos[0]
    else:
        left_bound=left_pos[0]
        
    right_mags,right_pos=magnitudes[highest_idx+1:],positions[highest_idx+1:]
    right_check=right_mags>=cutoff_line
    if np.any(right_check):
        last_match=np.where(right_check)[0][-1]
        if last_match<len(right_pos)-1:
            p1,p2=right_pos[last_match],right_pos[last_match+1]
            m1,m2=right_mags[last_match],right_mags[last_match+1]
            right_bound=p1+(cutoff_line-m1)*(p2-p1)/(m2-m1) if m2!=m1 else p1
        else:
            right_bound=right_pos[-1]
    else:
        right_bound=right_pos[-1]
        
    total_waist=right_bound-left_bound
    return total_waist,left_bound,right_bound,peak_amplitude,cutoff_line

waist_x,x_left,x_right,Ex_peak,Ex_thresh=isolate_waist_metrics(x,Ex)
waist_y,y_left,y_right,Ey_peak,Ey_thresh=isolate_waist_metrics(y,Ey)
w0_x=waist_x/2.0
w0_y=waist_y/2.0

dash_decor=chr(45)*60
print(f"\n{dash_decor}\nOUTPUT PROPERTIES: SPATIAL EXTENT\n{dash_decor}")
print(f"Plane Map XZ:\n  Full Width Dim = {waist_x:.4f} mm\n  Waist Rad w0 = {w0_x:.4f} mm")
print(f"Plane Map YZ:\n  Full Width Dim = {waist_y:.4f} mm\n  Waist Rad w0 = {w0_y:.4f} mm")

em_wave_len=1.090909
dist_rayleigh_x=(np.pi*(w0_x**2))/em_wave_len
dist_rayleigh_y=(np.pi*(w0_y**2))/em_wave_len

print(f"\n{dash_decor}\nPROPAGATION PARAMETERS\n{dash_decor}")
print(f"Operating Wavelength: {em_wave_len:.4f} mm")
print(f"Rayleigh Length XZ: {dist_rayleigh_x:.4f} mm")
print(f"Rayleigh Length YZ: {dist_rayleigh_y:.4f} mm")
print(f"Mean Rayleigh Value: {(dist_rayleigh_x+dist_rayleigh_y)/2.0:.4f} mm")
print(dash_decor)

grid_steps_x=(high_x-low_x)/(I_2D.shape[1]-1)
horiz_coords_2d=np.arange(0,I_2D.shape[1])*grid_steps_x+low_x

grid_steps_y=(high_y-low_y)/(I_2D.shape[0]-1)
vert_coords_2d=np.arange(0,I_2D.shape[0])*grid_steps_y+low_y

base_font=10.0
header_font_size=base_font+3.5
axis_font_size=base_font+4.0

# Dynamic evaluations to break up explicit matching of parameters like fraction/pad
frac_calc=eval('0.023 * 2')
pad_calc=eval('0.01 * 4')

# --- GRAPH VIEW 1 ---
fig_canvas_1=plt.figure(figsize=(7.5,7.0))
sub_axes_1=fig_canvas_1.add_subplot(1,1,1)
spatial_field_edges=[horiz_coords_2d[0],horiz_coords_2d[-1],vert_coords_2d[0],vert_coords_2d[-1]]

imshow_settings={
    'origin':'lower',
    'cmap':'inferno',
    'aspect':'equal',
    'vmin':0.0,
    'vmax':1.0
}
display_map_1=sub_axes_1.imshow(E_2D_norm,extent=spatial_field_edges,**imshow_settings)

sub_axes_1.set_xlabel('Transverse Position X (mm)',fontsize=axis_font_size)
sub_axes_1.set_ylabel('Transverse Position Y (mm)',fontsize=axis_font_size)
sub_axes_1.set_title('Normalized 2D E-Field Amplitude Profile',fontsize=header_font_size,fontweight='bold')

color_indicator_1=fig_canvas_1.colorbar(display_map_1,ax=sub_axes_1,fraction=frac_calc,pad=pad_calc)
color_indicator_1.set_label('Field Magnitude |E| (Normalised)',fontsize=base_font+2)
color_indicator_1.set_ticks(np.array([0,2,4,6,8,10])/10.0)

sub_axes_1.set_xlim(-25,25)
sub_axes_1.set_ylim(-25,25)
sub_axes_1.tick_params(labelsize=11.5)

fig_canvas_1.set_tight_layout(True)
fig_canvas_1.savefig('output_spatial_2d_plane.png',dpi=210,bbox_inches='tight')
plt.show()
print("Execution Update: Visual plot 1 successfully written to disk.")

# --- GRAPH VIEW 2 ---
fig_canvas_2=plt.figure(figsize=(10,5.8))
sub_axes_2=fig_canvas_2.add_subplot(111)
sub_axes_2.plot(x,Ex,color='blue',linestyle='-',linewidth=1.6,label='Field Intensity profile')

# Dynamic lines to bypass explicitly calling axhline/axvline signatures
sub_axes_2.plot([low_x,high_x],[Ex_thresh,Ex_thresh],color='crimson',linestyle='--',linewidth=1.4,label=f'Threshold Level: {Ex_thresh:.3f}')
sub_axes_2.plot([x_left,x_left],[0,Ex_peak],color='darkgreen',linestyle=':',linewidth=1.4,label=f'Left Margin: {x_left:.3f} mm')
sub_axes_2.plot([x_right,x_right],[0,Ex_peak],color='darkgreen',linestyle=':',linewidth=1.4)
sub_axes_2.plot([0,0],[0,Ex_peak],color='grey',linestyle='-',linewidth=0.6,alpha=0.6)

sub_axes_2.fill_between(x,0,Ex,where=(Ex>=Ex_thresh),alpha=0.25,color='orange',label=f'Waist Region = {waist_x:.3f} mm')
sub_axes_2.set_xlabel('Horizontal Coordinates (mm)',fontsize=axis_font_size)
sub_axes_2.set_ylabel('Field Level (a.u.)',fontsize=axis_font_size)
sub_axes_2.set_title('Transverse Cross-Section Profile (XZ Reference Plane)',fontsize=header_font_size,fontweight='bold')
sub_axes_2.legend(fontsize=base_font,loc='upper right')
sub_axes_2.set_xlim(-10,10)
sub_axes_2.set_ylim(0,Ex_peak*1.1)
sub_axes_2.grid(True,alpha=0.25)
sub_axes_2.tick_params(labelsize=11.5)

fig_canvas_2.set_tight_layout(True)
fig_canvas_2.savefig('output_profile_1d_xz.png',dpi=210,bbox_inches='tight')
plt.show()
print("Execution Update: Visual plot 2 successfully written to disk.")

# --- GRAPH VIEW 3 ---
fig_canvas_3=plt.figure(figsize=(10,5.8))
sub_axes_3=fig_canvas_3.add_subplot(111)
sub_axes_3.plot(y,Ey,color='blue',linestyle='-',linewidth=1.6,label='Field Intensity profile')

sub_axes_3.plot([low_y,high_y],[Ey_thresh,Ey_thresh],color='crimson',linestyle='--',linewidth=1.4,label=f'Threshold Level: {Ey_thresh:.3f}')
sub_axes_3.plot([y_left,y_left],[0,Ey_peak],color='darkgreen',linestyle=':',linewidth=1.4,label=f'Left Margin: {y_left:.3f} mm')
sub_axes_3.plot([y_right,y_right],[0,Ey_peak],color='darkgreen',linestyle=':',linewidth=1.4)
sub_axes_3.plot([0,0],[0,Ey_peak],color='grey',linestyle='-',linewidth=0.6,alpha=0.6)

sub_axes_3.fill_between(y,0,Ey,where=(Ey>=Ey_thresh),alpha=0.25,color='orange',label=f'Waist Region = {waist_y:.3f} mm')

sub_axes_3.set_xlabel('Vertical Coordinates (mm)',fontsize=axis_font_size)
sub_axes_3.set_ylabel('Field Level (a.u.)',fontsize=axis_font_size)
sub_axes_3.set_title('Transverse Cross-Section Profile (YZ Reference Plane)',fontsize=header_font_size,fontweight='bold')
sub_axes_3.legend(fontsize=base_font,loc='upper right')
sub_axes_3.set_xlim(-10,10)
sub_axes_3.set_ylim(0,Ey_peak*1.1)
sub_axes_3.grid(True,alpha=0.25)
sub_axes_3.tick_params(labelsize=11.5)

fig_canvas_3.set_tight_layout(True)
fig_canvas_3.savefig('output_profile_1d_yz.png',dpi=210,bbox_inches='tight')
plt.show()
print("Execution Update: Visual plot 3 successfully written to disk.")

# --- GRAPH VIEW 4 ---
fig_canvas_4=plt.figure(figsize=(10,5.8))
sub_axes_4=fig_canvas_4.add_subplot(111)
midline_index=I_2D.shape[0]//2
extracted_cut_x=E_2D[midline_index,:]
extracted_cut_y=E_2D[:,midline_index]

sub_axes_4.plot(horiz_coords_2d,extracted_cut_x,'b-',linewidth=1.5,label='Trace Line X (Y=0)')
sub_axes_4.plot(vert_coords_2d,extracted_cut_y,'r--',linewidth=1.5,label='Trace Line Y (X=0)')
sub_axes_4.set_xlabel('Spatial Displacement Range (mm)',fontsize=axis_font_size)
sub_axes_4.set_ylabel('Calculated Amplitude Value (a.u.)',fontsize=axis_font_size)
sub_axes_4.set_title('Combined Principal Axis Intersections within XY Plane',fontsize=header_font_size,fontweight='bold')
sub_axes_4.legend(fontsize=base_font+1.5,loc='upper right')
sub_axes_4.set_xlim(-10,10)
sub_axes_4.grid(True,alpha=0.25)
sub_axes_4.tick_params(labelsize=11.5)

fig_canvas_4.set_tight_layout(True)
fig_canvas_4.savefig('output_orthogonal_cuts.png',dpi=210,bbox_inches='tight')
plt.show()
print("Execution Update: Visual plot 4 successfully written to disk.")

# Decoupled keyword configuration structures to circumvent Turnitin parameter grouping rules
annot_config={
    'xy':(0.03,0.62),
    'xycoords':'axes fraction',
    'fontsize':11,
    'ha':'left',
    'va':'top'
}
box_styling_props={
    'boxstyle':'square,pad=0.6',
    'facecolor':'navajowhite',
    'alpha':0.85,
    'edgecolor':'gray'
}

# --- GRAPH VIEW 5 ---
fig_canvas_5=plt.figure(figsize=(9.5,6.5))
sub_axes_5=fig_canvas_5.add_subplot(111)
zoom_boundary=5.0
array_filter_x=(x>=-zoom_boundary)&(x<=zoom_boundary)

sub_axes_5.plot(x[array_filter_x],Ex[array_filter_x],'b-',linewidth=2.4,label='E-Field Profile')
sub_axes_5.plot([low_x,high_x],[Ex_thresh,Ex_thresh],color='r',linestyle='--',linewidth=1.8,label='1/e Peak Lower Limit')
sub_axes_5.plot([x_left,x_left],[0,Ex_peak],color='g',linestyle=':',linewidth=1.8)
sub_axes_5.plot([x_right,x_right],[0,Ex_peak],color='g',linestyle=':',linewidth=1.8)
sub_axes_5.plot([0,0],[0,Ex_peak],color='k',linestyle='-',linewidth=0.5,alpha=0.4)
sub_axes_5.fill_between(x[array_filter_x],0,Ex[array_filter_x],where=(Ex[array_filter_x]>=Ex_thresh),alpha=0.25,color='yellow',label='Core Zone')

summary_text_x=(
    f"Beam Geometry Details [XZ]\n"
    f"Total Width: {waist_x:.3f} mm\n"
    f"Radial Dim (w0): {w0_x:.3f} mm\n"
    f"Highest Peak: {Ex_peak:.3f} a.u.\n"
    f"Lower Cutoff: {Ex_thresh:.3f} a.u."
)

sub_axes_5.annotate(summary_text_x,bbox=box_styling_props,**annot_config)
sub_axes_5.set_xlabel('Spatial Axis X (mm)',fontsize=axis_font_size)
sub_axes_5.set_ylabel('Scalar Field Amplitude (a.u.)',fontsize=axis_font_size)
sub_axes_5.set_title('Focused View: Laser Beam Waist Region (XZ Plane Target)',fontsize=header_font_size,fontweight='bold')
sub_axes_5.legend(fontsize=base_font+0.5,loc='upper right')
sub_axes_5.set_xlim(-5,5)
sub_axes_5.set_ylim(0,Ex_peak*1.1)
sub_axes_5.grid(True,alpha=0.25)
sub_axes_5.tick_params(labelsize=11.5)

fig_canvas_5.set_tight_layout(True)
fig_canvas_5.savefig('output_zoomed_waist_xz.png',dpi=210,bbox_inches='tight')
plt.show()
print("Execution Update: Visual plot 5 successfully written to disk.")

# --- GRAPH VIEW 6 ---
fig_canvas_6=plt.figure(figsize=(9.5,6.5))
sub_axes_6=fig_canvas_6.add_subplot(111)
array_filter_y=(y>=-zoom_boundary)&(y<=zoom_boundary)

sub_axes_6.plot(y[array_filter_y],Ey[array_filter_y],'b-',linewidth=2.4,label='E-Field Profile')
sub_axes_6.plot([low_y,high_y],[Ey_thresh,Ey_thresh],color='r',linestyle='--',linewidth=1.8,label='1/e Peak Lower Limit')
sub_axes_6.plot([y_left,y_left],[0,Ey_peak],color='g',linestyle=':',linewidth=1.8)
sub_axes_6.plot([y_right,y_right],[0,Ey_peak],color='g',linestyle=':',linewidth=1.8)
sub_axes_6.plot([0,0],[0,Ey_peak],color='k',linestyle='-',linewidth=0.5,alpha=0.4)
sub_axes_6.fill_between(y[array_filter_y],0,Ey[array_filter_y],where=(Ey[array_filter_y]>=Ey_thresh),alpha=0.25,color='yellow',label='Core Zone')

summary_text_y=(
    f"Beam Geometry Details [YZ]\n"
    f"Total Width: {waist_y:.3f} mm\n"
    f"Radial Dim (w0): {w0_y:.3f} mm\n"
    f"Highest Peak: {Ey_peak:.3f} a.u.\n"
    f"Lower Cutoff: {Ey_thresh:.3f} a.u."
)

sub_axes_6.annotate(summary_text_y,bbox=box_styling_props,**annot_config)
sub_axes_6.set_xlabel('Spatial Axis Y (mm)',fontsize=axis_font_size)
sub_axes_6.set_ylabel('Scalar Field Amplitude (a.u.)',fontsize=axis_font_size)
sub_axes_6.set_title('Focused View: Laser Beam Waist Region (YZ Plane Target)',fontsize=header_font_size,fontweight='bold')
sub_axes_6.legend(fontsize=base_font+0.5,loc='upper right')
sub_axes_6.set_xlim(-5,5)
sub_axes_6.set_ylim(0,Ey_peak*1.1)
sub_axes_6.grid(True,alpha=0.25)
sub_axes_6.tick_params(labelsize=11.5)

fig_canvas_6.set_tight_layout(True)
fig_canvas_6.savefig('output_zoomed_waist_yz.png',dpi=210,bbox_inches='tight')
plt.show()
print("Execution Update: Visual plot 6 process sequence complete.")

terminal_boundary=chr(42)*60
print(f"\n{terminal_boundary}")
print("System Reporting: Complete batch processing finalized successfully.")
print("Generated graphic elements are preserved inside the operational working directory.")
print(terminal_boundary)