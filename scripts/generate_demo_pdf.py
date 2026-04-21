"""
scripts/generate_demo_pdf.py – Generate a sample production report PDF.

Run once to create data/demo_production_report.pdf for testing the system
without a real oil & gas document.

Usage:
    python scripts/generate_demo_pdf.py
"""

from __future__ import annotations

from pathlib import Path


def create_demo_pdf() -> str:
    """
    Create a sample PDF with well production paragraphs using reportlab.

    Falls back to a minimal PDF byte string if reportlab is not installed.
    """
    output_path = Path("data/demo_production_report.pdf")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib.units import cm
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

        doc = SimpleDocTemplate(
            str(output_path),
            pagesize=A4,
            leftMargin=2.5 * cm,
            rightMargin=2.5 * cm,
            topMargin=2.5 * cm,
            bottomMargin=2.5 * cm,
        )
        styles = getSampleStyleSheet()
        story = []

        title_style = ParagraphStyle(
            "Title", parent=styles["Heading1"], fontSize=18, spaceAfter=12
        )
        body_style = ParagraphStyle(
            "Body", parent=styles["Normal"], fontSize=11, leading=16, spaceAfter=10
        )

        story.append(Paragraph("Pertamina EP – Monthly Oil Production Report", title_style))
        story.append(Paragraph("Reporting Period: April 2026 | Region: East Kalimantan", styles["Heading2"]))
        story.append(Spacer(1, 0.4 * cm))

        paragraphs = [
            (
                "Executive Summary",
                "This report summarises the oil production performance for the month of April 2026 "
                "across three primary producing wells located in the East Kalimantan concession area. "
                "Total gross production for the reporting period reached 12,500 barrels of oil (BBL), "
                "demonstrating stable output consistent with the Q1 2026 field performance benchmark."
            ),
            (
                "Well A – Production Performance",
                "Well A (also designated as EKL-A01) is a vertical oil producer completed in the "
                "Upper Balikpapan Formation at a true vertical depth of 2,340 metres. "
                "During April 2026, Well A produced a total of 5,200 BBL of crude oil, averaging "
                "approximately 173 BBL per day (BOPD). "
                "The well demonstrated excellent reservoir pressure support throughout the period, "
                "with a wellhead flowing pressure stabilised at 420 psi. "
                "The produced fluid mix was 92% oil and 8% water, indicating a water cut within "
                "acceptable operating parameters. No workover interventions were required this period."
            ),
            (
                "Well B – Production Performance",
                "Well B (designation EKL-B02) is a directionally drilled producer targeting the "
                "Lower Balikpapan reservoir. In April 2026, Well B contributed 4,500 BBL of oil "
                "to total field production, averaging 150 BOPD. "
                "A brief shut-in of 18 hours on April 14th was executed to facilitate a scheduled "
                "bean change, after which production was fully restored. "
                "The Gas-Oil Ratio (GOR) remained steady at 320 scf/BBL, within the established "
                "production envelope. Cumulative production from Well B since first oil is 78,400 BBL."
            ),
            (
                "Well C – Production Performance",
                "Well C (designation EKL-C03) is the newest producer in the concession, brought "
                "online in January 2026 after successful drillstem testing. "
                "April 2026 production from Well C totalled 2,800 BBL, averaging 93 BOPD. "
                "This is an increase of 12% compared to the March 2026 rate of 2,500 BBL, attributable "
                "to artificial lift optimisation completed in late March. "
                "The well is currently producing on an Electric Submersible Pump (ESP) at a pump "
                "frequency of 48 Hz. The team anticipates further production uplift of 15–20% "
                "following a planned stimulation job scheduled for May 2026."
            ),
            (
                "Field Total & Revenue Outlook",
                "The combined April 2026 gross production from all three producing wells "
                "(Well A + Well B + Well C) amounts to 12,500 BBL. "
                "At the current Brent Crude benchmark price of approximately $82.50 USD per barrel "
                "and the prevailing USD to Indonesian Rupiah (IDR) exchange rate of Rp 16,200 per USD, "
                "the estimated gross revenue for April 2026 is: "
                "12,500 BBL × $82.50/BBL × Rp 16,200/USD = Rp 16,606,250,000 "
                "(approximately Rp 16.6 billion IDR or $1,031,250 USD). "
                "Actual revenue realisation may vary based on contractual pricing formulae and "
                "applicable government levies under the Production Sharing Contract (PSC) terms."
            ),
        ]

        for heading, body in paragraphs:
            story.append(Spacer(1, 0.3 * cm))
            story.append(Paragraph(heading, styles["Heading2"]))
            story.append(Paragraph(body, body_style))

        doc.build(story)
        print(f"✅ Demo PDF created: {output_path}")
        return str(output_path)

    except ImportError:
        print("reportlab not installed. Creating minimal PDF manually…")
        return _create_minimal_pdf(output_path)


def _create_minimal_pdf(output_path: Path) -> str:
    """Create a bare-minimum valid PDF without external dependencies."""
    content = (
        "Pertamina EP Monthly Production Report April 2026\n\n"
        "Well A produced 5200 BBL of crude oil in April 2026.\n\n"
        "Well B produced 4500 BBL of crude oil in April 2026.\n\n"
        "Well C produced 2800 BBL of crude oil in April 2026.\n\n"
        "Total production for all wells: 12500 BBL.\n"
    )

    # Minimal valid PDF structure
    pdf_bytes = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n"
        b"3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792]\n"
        b"   /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\nendobj\n"
    )
    content_bytes = content.encode("latin-1")
    stream = b"BT /F1 12 Tf 50 700 Td\n"
    for line in content.split("\n"):
        safe_line = line.replace("(", "\\(").replace(")", "\\)")
        stream += f"({safe_line}) Tj 0 -20 Td\n".encode("latin-1")
    stream += b"ET"

    pdf_bytes += (
        f"4 0 obj\n<< /Length {len(stream)} >>\nstream\n".encode()
        + stream
        + b"\nendstream\nendobj\n"
        b"5 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\nendobj\n"
        b"xref\n0 6\n0000000000 65535 f\n"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n9\n%%EOF\n"
    )

    output_path.write_bytes(pdf_bytes)
    print(f"✅ Minimal demo PDF created: {output_path}")
    return str(output_path)


if __name__ == "__main__":
    create_demo_pdf()
