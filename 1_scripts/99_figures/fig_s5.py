"""
Supplementary Figure 5: natural images: RF estimates from natural images vs sparse noise, tuning of labeled
neurons, and the feedforward/feedback motifs on natural-image responses.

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

dir_08b = pipeline_dir('08b_IM_tuning_labeled', 'out')
dir_08g = pipeline_dir('08g_rf_match_IM_RF', 'out')
dir_08d = pipeline_dir('08d_IM_linearRF', 'out')

rows = [
    [('a', os.path.join(dir_08d, 'TODO_IM_linearRF_examples.pdf')),
     ('b', os.path.join(dir_08g, 'TODO_rf_match_IM_RF.pdf')),
     ('c', os.path.join(dir_08b, 'TODO_IM_tuning_labeled.pdf'))],
]

#%% Check that all panels exist, then compose and save the figure:
missing = [p for row in rows for _, p in row if not os.path.exists(p)]
if missing:
    raise FileNotFoundError('Panel PDFs missing, run the numbered scripts first:\n  ' + '\n  '.join(missing))
outpath = os.path.join(FIGDIR, 'Figure_S5.pdf')
w, h = compose_pdf_panels(rows, outpath, margin_mm=3, hgap_mm=3, vgap_mm=3)
print('Saved %s (%.0f x %.0f mm)' % (outpath, w, h))
