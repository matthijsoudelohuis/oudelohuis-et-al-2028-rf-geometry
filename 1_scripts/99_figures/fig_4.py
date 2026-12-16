"""
Composes Main Figure 4 (V1-PM geometry relative to the preferred orientation, with the key checks across animals,
orientations and running vs stationary) from panel PDFs in 2_pipeline/<script>/out. Panel files marked TODO are
placeholders.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_06d = pipeline_dir('06d_GR_geometry_across', 'out')

rows = [
    [('a', os.path.join(dir_06d, 'TODO_GR_collinear_maps_V1-PM_PM-V1.pdf')),
     ('b', os.path.join(dir_06d, 'TODO_maps_per_dori_across.pdf')),
     ('c', os.path.join(dir_06d, 'TODO_CSI_RAI_across.pdf'))],
    [('d', os.path.join(dir_06d, 'TODO_CSI_per_animal.pdf')),
     ('e', os.path.join(dir_06d, 'TODO_CSI_per_orientation.pdf')),
     ('f', os.path.join(dir_06d, 'TODO_CSI_running_vs_stationary.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_4.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
