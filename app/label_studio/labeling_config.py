"""Label Studio labeling-interface XML for a list of classes.
"""


from __future__ import annotations

from xml.sax.saxutils import quoteattr


# Distinct box colours for the labeling interface (cycled for >24 classes;
# Label Studio shows the class name on every region, so colour isn't the only cue).
_COLORS = [
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
    "#0e9aa7", "#b5651d", "#8e44ad", "#7f8c8d", "#c0392b", "#16a085", "#d35400", "#2c3e50",
    "#f39c12", "#27ae60", "#9b59b6", "#34495e", "#e67e22", "#1abc9c", "#3498db", "#e74c3c",
]


def label_config(class_names: list[str]) -> str:
    labels = "\n".join(
        f'    <Label value={quoteattr(n)} background="{_COLORS[i % len(_COLORS)]}"/>'
        for i, n in enumerate(class_names)
    )
    return (
        "<View>\n"
        '  <Image name="image" value="$image" zoom="true" zoomControl="true" rotateControl="false"/>\n'
        '  <RectangleLabels name="label" toName="image">\n'
        f"{labels}\n"
        "  </RectangleLabels>\n"
        "</View>\n"
    )
