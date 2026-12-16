"""
Composes Supplementary Figure 3 (validation of the rotated delta RF maps) from panel PDFs in
2_pipeline/<script>/out. Panel files marked TODO are placeholders.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_06a = pipeline_dir('06a_validation_collinear', 'out')
dir_06c = pipeline_dir('06c_GR_collinear', 'out')

rows = [
    [('a', os.path.join(dir_06a, 'TODO_synthetic_collinear_map.pdf')),
     ('b', os.path.join(dir_06a, 'TODO_shuffle_null_maps.pdf')),
     ('c', os.path.join(dir_06c, 'TODO_maps_per_session.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S3.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
