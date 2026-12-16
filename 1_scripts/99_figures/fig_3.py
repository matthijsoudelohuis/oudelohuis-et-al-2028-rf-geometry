"""
Main Figure 3: tuning-dependent RF geometry within area: 2D delta RF maps rotated to the preferred
orientation, collinear surround for co-tuned pairs (SP and GR), RAI and CSI per delta ori.

Composes the panel PDFs made by the numbered scripts (2_pipeline/<script>/out) at their native print size.
To update a panel, re-run that script (or its promoted rfgeometry.plots function), then this one.
Panel file names marked TODO are placeholders: replace them once the panel is final. The layout follows
analysis_plan.md section 9 and will change with the manuscript.
"""

#%%
import os
from rfgeometry.figlib import compose_pdf_panels
from rfgeometry.paths import output_dir, pipeline_dir

FIGDIR = output_dir('figures')

dir_06b = pipeline_dir('06b_SP_collinear', 'out')
dir_06c = pipeline_dir('06c_GR_collinear', 'out')
dir_06d = pipeline_dir('06d_GR_centerinh_dOri', 'out')

rows = [
    [('a', os.path.join(dir_06b, 'TODO_SP_collinear_maps_within.pdf')),
     ('b', os.path.join(dir_06c, 'TODO_GR_collinear_maps_within.pdf')),
     ('c', os.path.join(dir_06c, 'TODO_GR_maps_per_dori_within.pdf'))],
    [('d', os.path.join(dir_06c, 'TODO_RAI_per_dori_within.pdf')),
     ('e', os.path.join(dir_06c, 'TODO_CSI_per_dori_within.pdf')),
     ('f', os.path.join(dir_06d, 'TODO_center_inhibition_dori.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_3.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
