"""
Composes Supplementary Figure 4 (GN gratings: collinear maps, CSI and RAI) from panel PDFs in
2_pipeline/<script>/out. Panel files marked TODO are placeholders.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_05f = pipeline_dir('05f_GN_geometry_within', 'out')
dir_06e = pipeline_dir('06e_GN_geometry_across', 'out')

rows = [
    [('a', os.path.join(dir_05f, 'TODO_GN_collinear_maps.pdf')),
     ('b', os.path.join(dir_06e, 'TODO_GN_CSI_RAI.pdf')),
     ('c', os.path.join(dir_06e, 'TODO_GN_speed.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S4.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
