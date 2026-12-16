"""
Supplementary Figure 4: gratings with center orientation x speed (GN): collinear maps and CSI/RAI within
and across areas, dependence on stimulus speed.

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

dir_06e = pipeline_dir('06e_GN_collinear', 'out')

rows = [
    [('a', os.path.join(dir_06e, 'TODO_GN_collinear_maps.pdf')),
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
