import unittest

from gia_report import diagram_fields, report_fields


GIA_PANEL = """\
GIA NATURAL DIAMOND GRADING REPORT
March 12, 2024
GIA Report Number .......... 2345678901
Shape and Cutting Style ..... Round Brilliant
Measurements ..... 8.00 - 8.04 x 4.82 mm
Carat Weight ............. 1.95 carat
Color Grade .......... G
Clarity Grade ..........VS2
"""

OCR_LABELS = {
    "table_pct": "57%", "crown_pct": "15.0%", "pavilion_pct": "43.0%",
    "crown_angle": "34.50", "pavilion_angle": "40.8°", "depth_pct": "60.1%",
    "girdle": "medium (faceted) 2.5%", "culet": "none",
    "star_pct": "500/0", "lower_half_pct": "75%",
}


class GiaImportTests(unittest.TestCase):
    def test_facsimile_panel_and_ocr(self):
        report = report_fields(GIA_PANEL)
        self.assertEqual(report["report"], "2345678901")
        self.assertEqual(report["measurements_mm"], [8.02, 8.02, 4.82])
        self.assertEqual(report["diameter_range_mm"], (8.00, 8.04))
        self.assertEqual(report["carat"], 1.95)
        self.assertEqual(report["color_grade"], "G")
        self.assertEqual(report["clarity"], "VS2")
        props = diagram_fields(OCR_LABELS, report["measurements_mm"])
        self.assertEqual(props["table_pct"], 57)
        self.assertEqual(props["crown_angle"], 34.5)
        self.assertEqual(props["pavilion_angle"], 40.8)
        self.assertEqual(props["girdle_pct_val"], 2.5)
        self.assertEqual(props["girdle_finish"], "faceted")
        self.assertEqual(props["star_pct"], 50)
        self.assertEqual(props["lower_half_pct"], 75)

    def test_other_cut_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "supported round-brilliant layout"):
            report_fields(GIA_PANEL.replace("Round Brilliant", "Oval Brilliant"))

    def test_missing_geometry_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "table_pct"):
            diagram_fields(dict(OCR_LABELS, table_pct=""), [8.02, 8.02, 4.82])

    def test_inconsistent_depth_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            diagram_fields(dict(OCR_LABELS, depth_pct="66.1%"), [8.02, 8.02, 4.82])
