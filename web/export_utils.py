"""
CSV & Native Excel (.xlsx) Report Export Utilities for Smart Parking System.
Zero-dependency pure-Python OOXML (.xlsx) builder with UTF-8 Vietnamese support,
styled header rows, and auto-sized columns.
"""

import csv
import io
import zipfile
from typing import Any, Dict, List, Optional, Tuple
from xml.sax.saxutils import escape as xml_escape


SESSION_HEADERS = [
    "ID Phiên",
    "Biển Số Xe",
    "Tài Xế",
    "Thời Gian Vào",
    "Thời Gian Ra",
    "Thời Gian Gửi (phút)",
    "Phí Dịch Vụ (VNĐ)",
    "Độ Khớp Mặt (%)",
    "Trạng Thái",
]


def _format_session_row(sess: Dict[str, Any]) -> List[Any]:
    is_active = sess.get("active") == 1
    dur = sess.get("current_duration_minutes") if is_active else sess.get("duration_minutes")
    dur_val: Any = round(float(dur), 1) if dur is not None else ""
    fee = sess.get("estimated_fee_vnd") if is_active else sess.get("fee_vnd")
    fee_val: Any = int(fee) if fee is not None else 0
    score = sess.get("match_score")
    score_val: Any = round(float(score) * 100.0, 1) if score is not None else ""
    status_txt = "Đang đỗ" if is_active else "Đã ra"

    return [
        int(sess.get("id", 0)),
        str(sess.get("plate") or ""),
        str(sess.get("person_name") or ""),
        str(sess.get("time_in") or ""),
        str(sess.get("time_out") or ""),
        dur_val,
        fee_val,
        score_val,
        status_txt,
    ]


def generate_sessions_csv(sessions: List[Dict[str, Any]]) -> bytes:
    """Generate UTF-8 BOM CSV bytes so Excel displays Vietnamese diacritics cleanly."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(SESSION_HEADERS)
    for sess in sessions:
        writer.writerow(_format_session_row(sess))
    return ("\ufeff" + buf.getvalue()).encode("utf-8")


def _col_letter(col_idx: int) -> str:
    """Convert 1-based column index to Excel column letters (1->A, 27->AA)."""
    letters = []
    while col_idx > 0:
        col_idx, rem = divmod(col_idx - 1, 26)
        letters.append(chr(65 + rem))
    return "".join(reversed(letters))


def _build_worksheet_xml(rows: List[List[Any]], col_widths: Optional[List[float]] = None) -> str:
    """Build a valid OOXML worksheet XML string with styled header row (style s=1)."""
    lines: List[str] = [
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>',
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">',
    ]

    if col_widths:
        lines.append("<cols>")
        for idx, width in enumerate(col_widths, start=1):
            lines.append(f'<col min="{idx}" max="{idx}" width="{width:.1f}" customWidth="1"/>')
        lines.append("</cols>")

    lines.append("<sheetData>")
    for r_idx, row in enumerate(rows, start=1):
        style_attr = ' s="1"' if r_idx == 1 else ""
        lines.append(f'<row r="{r_idx}">')
        for c_idx, val in enumerate(row, start=1):
            ref = f"{_col_letter(c_idx)}{r_idx}"
            if val is None or val == "":
                continue
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                lines.append(f'<c r="{ref}"{style_attr}><v>{val}</v></c>')
            else:
                text = xml_escape(str(val))
                lines.append(f'<c r="{ref}" t="inlineStr"{style_attr}><is><t>{text}</t></is></c>')
        lines.append("</row>")

    lines.append("</sheetData>")
    lines.append("</worksheet>")
    return "".join(lines)


def generate_sessions_xlsx(
    sessions: List[Dict[str, Any]],
    stats: Optional[Dict[str, Any]] = None,
) -> bytes:
    """
    Generate a native Excel (.xlsx) workbook with:
      - Sheet 1: DanhSachXe (detailed filtered sessions)
      - Sheet 2: ThongKeTongQuan (summary statistics, if provided)
    """
    sheets: List[Tuple[str, List[List[Any]], List[float]]] = []

    session_rows: List[List[Any]] = [SESSION_HEADERS]
    for sess in sessions:
        session_rows.append(_format_session_row(sess))
    sheets.append(("DanhSachXe", session_rows, [11, 16, 18, 21, 21, 20, 18, 17, 14]))

    if stats:
        stat_rows: List[List[Any]] = [
            ["Chỉ Số Thống Kê", "Giá Trị"],
            ["Tổng lượt xe vào", stats.get("total_sessions", 0)],
            ["Xe đang đỗ hiện tại", stats.get("active_sessions", 0)],
            ["Lượt xe đã ra", stats.get("completed_sessions", 0)],
            ["Số biển số duy nhất", stats.get("unique_plates", 0)],
            ["Tổng doanh thu (VNĐ)", stats.get("total_revenue_vnd", 0)],
            ["Doanh thu hôm nay (VNĐ)", stats.get("today_revenue_vnd", 0)],
            ["Thời gian gửi trung bình (phút)", stats.get("avg_duration_minutes", 0.0)],
            ["Thời gian gửi lâu nhất (phút)", stats.get("max_duration_minutes", 0.0)],
            ["Lượt vào hôm nay", stats.get("today_entries", 0)],
            ["Lượt ra hôm nay", stats.get("today_exits", 0)],
        ]
        if stats.get("top_plates"):
            stat_rows.append(["", ""])
            stat_rows.append(["Top Biển Số Gửi Nhiều Nhất", "Số Lượt"])
            for item in stats["top_plates"]:
                stat_rows.append([item["plate"], item["visits"]])
        sheets.append(("ThongKeTongQuan", stat_rows, [32, 18]))

    content_types_overrides = [
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>',
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>',
    ]
    workbook_sheets = []
    workbook_rels = [
        '<Relationship Id="rIdStyles" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
    ]

    for idx, (sheet_name, _, _) in enumerate(sheets, start=1):
        content_types_overrides.append(
            f'<Override PartName="/xl/worksheets/sheet{idx}.xml" '
            f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        )
        workbook_sheets.append(
            f'<sheet name="{xml_escape(sheet_name)}" sheetId="{idx}" r:id="rId{idx}"/>'
        )
        workbook_rels.append(
            f'<Relationship Id="rId{idx}" '
            f'Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" '
            f'Target="worksheets/sheet{idx}.xml"/>'
        )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        + "".join(content_types_overrides)
        + "</Types>"
    )

    root_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )

    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        "<sheets>"
        + "".join(workbook_sheets)
        + "</sheets></workbook>"
    )

    workbook_rels_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        + "".join(workbook_rels)
        + "</Relationships>"
    )

    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="2">'
        '<font><sz val="11"/><name val="Calibri"/></font>'
        '<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/></font>'
        '</fonts>'
        '<fills count="3">'
        '<fill><patternFill patternType="none"/></fill>'
        '<fill><patternFill patternType="gray125"/></fill>'
        '<fill><patternFill patternType="solid"><fgColor rgb="FF1E3A8A"/><bgColor indexed="64"/></patternFill></fill>'
        '</fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="2">'
        '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
        '<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1"/>'
        '</cellXfs>'
        '</styleSheet>'
    )

    out = io.BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", root_rels_xml)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", workbook_rels_xml)
        zf.writestr("xl/styles.xml", styles_xml)
        for idx, (_, rows, widths) in enumerate(sheets, start=1):
            zf.writestr(f"xl/worksheets/sheet{idx}.xml", _build_worksheet_xml(rows, widths))

    return out.getvalue()
