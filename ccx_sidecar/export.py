"""Portable client reports for a stored run."""

import csv
from io import BytesIO, StringIO
from xml.sax.saxutils import escape

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import LongTable, Paragraph, SimpleDocTemplate, Spacer, TableStyle


def cell(value):
    if isinstance(value, (tuple, list)):
        return ", ".join(map(str, value))
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def sections(run):
    result = run["result"]
    yield "Summary", [{"metric": key, "value": value} for key, value in result["summary"].items()]
    yield from result["tables"].items()


def csv_bytes(run):
    stream = StringIO(newline="")
    writer = csv.writer(stream)
    for title, rows in sections(run):
        writer.writerow([cell(title)])
        if rows:
            writer.writerow(rows[0].keys())
            writer.writerows([cell(row.get(key)) for key in rows[0]] for row in rows)
        writer.writerow([])
    return stream.getvalue().encode("utf-8-sig")


def excel_bytes(run):
    output = BytesIO()
    book = Workbook()
    metadata = book.active
    metadata.title = "Run"
    for label, value in (("Name", run["name"]), ("Date (UTC)", run["created_at"]),
                         ("Engine version", run["engine_version"])):
        metadata.append([label, cell(value)])
    for title, rows in sections(run):
        tab = book.create_sheet(title[:31])
        if not rows:
            continue
        tab.append(list(rows[0]))
        for row in rows:
            tab.append([cell(row.get(key)) for key in rows[0]])
        tab.freeze_panes = "A2"
        tab.auto_filter.ref = tab.dimensions
        for header in tab[1]:
            header.font = Font(bold=True, color="FFFFFF")
            header.fill = PatternFill("solid", fgColor="0F172A")
        for col in tab.columns:
            tab.column_dimensions[col[0].column_letter].width = min(45, max(12, len(str(col[0].value)) + 3))
    book.save(output)
    return output.getvalue()


def pdf_bytes(run):
    out = BytesIO()
    styles = getSampleStyleSheet()
    styles["BodyText"].fontSize = 8
    styles["BodyText"].leading = 10

    def paragraph(value, style="BodyText"):
        value = "—" if value is None else str(value)
        return Paragraph(escape(value).replace("\n", "<br/>"), styles[style])

    block = [paragraph(run["name"], "Title"),
             paragraph(f"Run date (UTC) {run['created_at']} · Engine {run['engine_version']}"), Spacer(1, 12)]
    for title, rows in sections(run):
        block.append(paragraph(title, "Heading2"))
        if not rows:
            block.append(paragraph("No rows."))
            continue
        keys = list(rows[0])
        if len(rows) > 40:
            block.append(paragraph(f"First 40 of {len(rows)} rows. Full results are available in Excel and CSV."))
        for start in range(0, len(keys), 7):
            columns = keys[start:start + 7]
            values = [[paragraph(key) for key in columns]]
            for row in rows[:40]:
                values.append([paragraph(row.get(key)) for key in columns])
            table = LongTable(values, colWidths=[720 / len(columns)] * len(columns), repeatRows=1, hAlign="LEFT")
            table.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E2E8F0")),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            block.extend([table, Spacer(1, 8)])
    SimpleDocTemplate(out, pagesize=landscape(A4), leftMargin=45, rightMargin=45, topMargin=35,
                      bottomMargin=35, title=run["name"]).build(block)
    return out.getvalue()


FORMATS = {
    "csv": ("text/csv", csv_bytes),
    "xlsx": ("application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", excel_bytes),
    "pdf": ("application/pdf", pdf_bytes),
}
