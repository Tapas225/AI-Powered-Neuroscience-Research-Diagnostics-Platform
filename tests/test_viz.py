import numpy as np

from neurodx import viz
from neurodx.config import CHBMIT_CHANNELS


def test_all_chbmit_channels_have_scalp_positions():
    pos, keep = viz.channel_positions(CHBMIT_CHANNELS)
    assert keep == list(range(len(CHBMIT_CHANNELS)))
    assert (np.hypot(pos[:, 0], pos[:, 1]) < 1).all()
    left = pos[CHBMIT_CHANNELS.index("T7-P7")]
    right = pos[CHBMIT_CHANNELS.index("T8-P8")]
    assert left[0] < 0 < right[0]


def test_figures_render(tmp_path):
    rng = np.random.default_rng(0)
    fig = viz.scalp_topomap(rng.random(18), CHBMIT_CHANNELS, "t")
    fig.savefig(tmp_path / "t.png")
    starts = np.arange(0, 100, 2.0)
    p = np.zeros(len(starts))
    fig = viz.eeg_probability_overlay(rng.standard_normal((18, 256 * 104)), 256.0, CHBMIT_CHANNELS,
                                      starts, 4.0, p)
    fig.savefig(tmp_path / "o.png")
    out = viz.interactive_timeline(tmp_path / "i.html", starts, 4.0, p, p, rng.random((18, len(starts))),
                                   CHBMIT_CHANNELS, 0.5, [], "<script>x</script>")
    html = out.read_text()
    assert "Plotly.newPlot" in html and "<title><script>" not in html
