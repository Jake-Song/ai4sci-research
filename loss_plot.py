"""Dependency-free SVG rendering for training and validation loss curves."""

from __future__ import annotations

from pathlib import Path

LossPoint = tuple[float, float]


def write_loss_graph(
    training: list[LossPoint],
    validation: list[LossPoint],
    path: Path,
) -> Path:
    """Write training and validation BPB histories to an SVG graph."""
    if not training:
        raise ValueError("training loss history cannot be empty")
    if not validation:
        raise ValueError("validation loss history cannot be empty")

    width, height = 960, 540
    left, right, top, bottom = 82, 28, 54, 66
    plot_width = width - left - right
    plot_height = height - top - bottom
    all_points = training + validation
    max_seconds = max(point[0] for point in all_points)
    max_seconds = max(max_seconds, 1e-9)
    losses = [point[1] for point in all_points]
    minimum_loss = min(losses)
    maximum_loss = max(losses)
    loss_span = max(maximum_loss - minimum_loss, 0.1)
    minimum_loss = max(0.0, minimum_loss - 0.05 * loss_span)
    maximum_loss += 0.05 * loss_span
    loss_span = maximum_loss - minimum_loss

    def graph_x(seconds: float) -> float:
        return left + (seconds / max_seconds) * plot_width

    def graph_y(loss: float) -> float:
        return top + ((maximum_loss - loss) / loss_span) * plot_height

    def polyline(points: list[LossPoint]) -> str:
        return " ".join(
            f"{graph_x(seconds):.2f},{graph_y(loss):.2f}"
            for seconds, loss in points
        )

    elements = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="540" '
        'viewBox="0 0 960 540" role="img" '
        'aria-labelledby="title description">',
        '<title id="title">Training and validation loss</title>',
        '<desc id="description">Bits per byte over optimizer time.</desc>',
        '<rect width="960" height="540" fill="#ffffff"/>',
        '<text x="480" y="30" text-anchor="middle" font-family="sans-serif" '
        'font-size="22" font-weight="600" fill="#111827">Loss curves</text>',
    ]

    for tick in range(6):
        fraction = tick / 5
        x = left + fraction * plot_width
        seconds = fraction * max_seconds
        elements.extend(
            [
                f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" '
                f'y2="{top + plot_height}" stroke="#e5e7eb"/>',
                f'<text x="{x:.2f}" y="{top + plot_height + 24}" '
                'text-anchor="middle" font-family="sans-serif" font-size="12" '
                f'fill="#4b5563">{seconds:.0f}</text>',
            ]
        )

        y = top + fraction * plot_height
        loss = maximum_loss - fraction * loss_span
        elements.extend(
            [
                f'<line x1="{left}" y1="{y:.2f}" x2="{left + plot_width}" '
                f'y2="{y:.2f}" stroke="#e5e7eb"/>',
                f'<text x="{left - 12}" y="{y + 4:.2f}" text-anchor="end" '
                'font-family="sans-serif" font-size="12" '
                f'fill="#4b5563">{loss:.2f}</text>',
            ]
        )

    elements.extend(
        [
            f'<line x1="{left}" y1="{top + plot_height}" '
            f'x2="{left + plot_width}" y2="{top + plot_height}" '
            'stroke="#111827" stroke-width="1.5"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" '
            f'y2="{top + plot_height}" stroke="#111827" stroke-width="1.5"/>',
            f'<polyline points="{polyline(training)}" fill="none" '
            'stroke="#2563eb" stroke-width="2" stroke-linejoin="round"/>',
            f'<polyline points="{polyline(validation)}" fill="none" '
            'stroke="#f97316" stroke-width="3" stroke-linejoin="round"/>',
        ]
    )
    elements.extend(
        f'<circle cx="{graph_x(seconds):.2f}" cy="{graph_y(loss):.2f}" r="4" '
        'fill="#f97316" stroke="#ffffff" stroke-width="1.5"/>'
        for seconds, loss in validation
    )
    elements.extend(
        [
            '<text x="507" y="526" text-anchor="middle" font-family="sans-serif" '
            'font-size="14" fill="#111827">Optimizer time (seconds)</text>',
            '<text x="20" y="264" text-anchor="middle" font-family="sans-serif" '
            'font-size="14" fill="#111827" transform="rotate(-90 20 264)">'
            'Loss (bits per byte)</text>',
            '<line x1="700" y1="29" x2="730" y2="29" stroke="#2563eb" '
            'stroke-width="2"/>',
            '<text x="738" y="33" font-family="sans-serif" font-size="12" '
            'fill="#111827">Training BPB</text>',
            '<line x1="824" y1="29" x2="854" y2="29" stroke="#f97316" '
            'stroke-width="3"/>',
            '<text x="862" y="33" font-family="sans-serif" font-size="12" '
            'fill="#111827">Validation BPB</text>',
            "</svg>",
        ]
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(elements) + "\n", encoding="utf-8")
    return path
