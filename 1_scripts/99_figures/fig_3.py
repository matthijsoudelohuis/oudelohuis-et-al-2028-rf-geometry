"""
Composes Main Figure 3 (tuning-dependent RF geometry within area: rotated delta RF maps, collinear surround, RAI
and CSI per delta ori) from panel PDFs in 2_pipeline/<script>/out. Panel files marked TODO are placeholders.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_05g = pipeline_dir('05g_SP_geometry_within', 'out')
dir_05e = pipeline_dir('05e_GR_geometry_within', 'out')
dir_07g = pipeline_dir('07g_GR_centerinh_dOri', 'out')

rows = [
    [('a', os.path.join(dir_05g, 'TODO_SP_collinear_maps_within.pdf')),
     ('b', os.path.join(dir_05e, 'TODO_GR_collinear_maps_within.pdf')),
     ('c', os.path.join(dir_05e, 'TODO_GR_maps_per_dori_within.pdf'))],
    [('d', os.path.join(dir_05e, 'TODO_RAI_per_dori_within.pdf')),
     ('e', os.path.join(dir_05e, 'TODO_CSI_per_dori_within.pdf')),
     ('f', os.path.join(dir_07g, 'TODO_center_inhibition_dori.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_3.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
