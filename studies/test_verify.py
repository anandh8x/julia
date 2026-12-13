"""Adversarial checks for the certificate reader."""
import json
import unittest

from verify import ROOT, verify


class CertificateTests(unittest.TestCase):
    cases = json.loads((ROOT / "cases.json").read_text())

    def test_missing_defense(self):
        lines = (ROOT / "kasparyan.txt").read_text().splitlines()
        with self.assertRaises(AssertionError):
            verify(self.cases["kasparyan"]["fen"], 7, "\n".join(lines[1:]))

    def test_stalemate_is_not_mate(self):
        fen = "7k/5K2/8/6Q1/8/8/8/8 w - - 0 1"
        with self.assertRaises(AssertionError):
            verify(fen, 1, "info string leaf g5g6")

    def test_claimable_draw(self):
        fen = self.cases["kasparyan"]["fen"].replace(" 0 1", " 98 1")
        with self.assertRaises(AssertionError):
            verify(fen, 7, (ROOT / "kasparyan.txt").read_text())

    def test_breached_wall(self):
        fen = self.cases["elkies"]["fen"].replace("2PpP1P1", "2P1P1P1")
        with self.assertRaises(AssertionError):
            verify(fen, 0, (ROOT / "elkies.txt").read_text())

    def test_no_cycle(self):
        with self.assertRaises(AssertionError):
            verify(self.cases["elkies"]["fen"], 0, "info string proof d1c1 cycle")


if __name__ == "__main__":
    unittest.main()
