"""
Main Figure 4: across-area (V1-PM) geometry: correlations depend on the RF offset relative to the preferred
orientation; consistency across animals, per orientation and for running vs stationary (analysis_plan.md, key checks).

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

dir_06c = pipeline_dir('06c_GR_collinear', 'out')

rows = [
    [('a', os.path.join(dir_06c, 'TODO_GR_collinear_maps_V1-PM_PM-V1.pdf')),
     ('b', os.path.join(dir_06c, 'TODO_maps_per_dori_across.pdf')),
     ('c', os.path.join(dir_06c, 'TODO_CSI_RAI_across.pdf'))],
    [('d', os.path.join(dir_06c, 'TODO_CSI_per_animal.pdf')),
     ('e', os.path.join(dir_06c, 'TODO_CSI_per_orientation.pdf')),
     ('f', os.path.join(dir_06c, 'TODO_CSI_running_vs_stationary.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_4.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
